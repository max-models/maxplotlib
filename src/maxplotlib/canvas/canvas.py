import copy
import functools
import os
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from typing import Mapping

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from plotly.subplots import make_subplots
from tikzfigure import TikzFigure

from maxplotlib.backends.matplotlib.utils import (
    set_size,
    setup_plotstyle,
    setup_tex_fonts,
)
from maxplotlib.backends.plotext import PlotextFigure, create_plotext_figure
from maxplotlib.colors.colors import Color
from maxplotlib.linestyle.linestyle import Linestyle
from maxplotlib.subfigure.line_plot import LinePlot
from maxplotlib.subfigure.plotly_styles import font_style
from maxplotlib.utils import xarray_support
from maxplotlib.utils.options import Backends, check_backend


@dataclass(frozen=True)
class SubplotSpacing:
    """Typed spacing configuration for subplot grids."""

    wspace: float = 0.08
    hspace: float = 0.1

    def to_gridspec_kw(self) -> dict[str, float]:
        return {"wspace": self.wspace, "hspace": self.hspace}


def _share_mode(value, name: str) -> str:
    """Return ``"all"``, ``"row"``, ``"col"`` or ``"none"`` for a sharex/sharey value."""
    if value is True:
        return "all"
    if value is False or value is None:
        return "none"
    if value in ("all", "row", "col", "none"):
        return value
    raise ValueError(
        f"{name} must be a bool or one of 'all', 'row', 'col', 'none', got {value!r}"
    )


def _parse_bool_env_var(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _running_in_jupyter() -> bool:
    """Return whether the current process is running in a Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False

    shell = get_ipython()
    return shell is not None and "IPKernelApp" in getattr(shell, "config", {})


def _display_matplotlib_figure_in_notebook(fig) -> bool:
    """Display a Matplotlib figure through IPython when running in Jupyter."""
    try:
        from IPython.display import display
    except ImportError:
        return False

    if not _running_in_jupyter():
        return False

    display(fig)
    return True


_MATPLOTLIB_LOC_TO_PLOTLY_ANCHOR = {
    "upper right": dict(x=1.0, y=1.0, xanchor="right", yanchor="top"),
    "upper left": dict(x=0.0, y=1.0, xanchor="left", yanchor="top"),
    "lower right": dict(x=1.0, y=0.0, xanchor="right", yanchor="bottom"),
    "lower left": dict(x=0.0, y=0.0, xanchor="left", yanchor="bottom"),
    "upper center": dict(x=0.5, y=1.0, xanchor="center", yanchor="top"),
    "lower center": dict(x=0.5, y=0.0, xanchor="center", yanchor="bottom"),
    "center left": dict(x=0.0, y=0.5, xanchor="left", yanchor="middle"),
    "center right": dict(x=1.0, y=0.5, xanchor="right", yanchor="middle"),
    "center": dict(x=0.5, y=0.5, xanchor="center", yanchor="middle"),
    "right": dict(x=1.0, y=0.5, xanchor="right", yanchor="middle"),
}


def _plotly_legend_kwargs(legend_kwargs, fontsize):
    """Translate Matplotlib ``ax.legend()`` keywords into Plotly's legend.

    Only the settings that map cleanly are translated (position via ``loc``,
    ``title``, ``fontsize``, and a two-or-more-column ``ncol`` as horizontal
    orientation); "best"/unrecognized locations and other Matplotlib-only
    legend options (``handlelength``, ``framealpha``, ...) are left at
    Plotly's defaults rather than guessed at.
    """
    if not legend_kwargs:
        return {}
    layout = {}
    loc = legend_kwargs.get("loc")
    if isinstance(loc, str):
        layout.update(_MATPLOTLIB_LOC_TO_PLOTLY_ANCHOR.get(loc, {}))
    if legend_kwargs.get("title") is not None:
        layout["title"] = dict(text=legend_kwargs["title"])
    if legend_kwargs.get("fontsize") is not None:
        layout["font"] = font_style({"fontsize": legend_kwargs["fontsize"]}, fontsize)
    if legend_kwargs.get("ncol", legend_kwargs.get("ncols", 1)) not in (None, 1):
        layout["orientation"] = "h"
    return layout


def _on_plotly_axes(item: dict, xref: str, yref: str) -> dict:
    """Refer a shape or an annotation of a subplot to the axes of that subplot.

    A ``LinePlot`` does not know its place in the figure: it calls its own axes ``x`` and
    ``y`` (the default) and their domains ``x domain`` and ``y domain``. References to the
    paper stay, and so does an arrow tail without a reference, which is in pixels.
    """
    item = {"xref": "x", "yref": "y", **item}
    for key, own, ref in (
        ("xref", "x", xref),
        ("axref", "x", xref),
        ("yref", "y", yref),
        ("ayref", "y", yref),
    ):
        if item.get(key) in (own, f"{own} domain"):
            item[key] = item[key].replace(own, ref, 1)
    return item


def _axline_ends(axline, xaxis, yaxis) -> dict | None:
    """The ends of an infinite line at the ranges of its axes, ``None`` if it misses them.

    ``axline`` is a point and the slope, on the scale of the screen as the ranges are.
    """
    x, y, slope = axline
    places = [(end, y + (end - x) * slope) for end in xaxis.range]
    places += [(x + (end - y) / slope, end) for end in yaxis.range]
    # A line crosses the sides of the subplot at the middle two of the four places
    ends = np.array(sorted(places)[1:3])
    for middle, limits in zip(ends.mean(axis=0), (xaxis.range, yaxis.range)):
        if not min(limits) <= middle <= max(limits):
            return None
    (x0, x1), (y0, y1) = (
        10**values if axis.type == "log" else values
        for axis, values in zip((xaxis, yaxis), ends.T)
    )
    return dict(x0=float(x0), x1=float(x1), y0=float(y0), y1=float(y1))


def _add_plotly_objects(fig, subplot, shapes, annotations, xaxis, yaxis) -> None:
    """Add the shapes and annotations of a subplot to its axes.

    Plotly places annotations on a log axis by the logarithm, but shapes by the value.
    """
    xref, yref = (axis.plotly_name.replace("axis", "") for axis in (xaxis, yaxis))
    for index, shape in enumerate(shapes):
        if index in subplot._plotly_axlines:
            ends = _axline_ends(subplot._plotly_axlines[index], xaxis, yaxis)
            if ends is None:
                continue
            shape = {**shape, **ends}
        fig.add_shape(_on_plotly_axes(shape, xref, yref))
    for annotation in annotations:
        annotation = dict(annotation)
        places = [
            ("x", annotation.get("xref", "x")),
            ("y", annotation.get("yref", "y")),
        ]
        places += [(key, annotation.get(f"{key}ref")) for key in ("ax", "ay")]
        for key, ref in places:
            if ref not in ("x", "y") or subplot._plotext_axis_scale(ref) != "log":
                continue
            if annotation[key] <= 0:
                warnings.warn(
                    f"{annotation.get('text') or 'an arrow'!r} is left out: its place "
                    f"{annotation[key]} is not on a log axis",
                    stacklevel=2,
                )
                break
            annotation[key] = float(np.log10(annotation[key]))
        else:
            fig.add_annotation(_on_plotly_axes(annotation, xref, yref))


def _without_limits_off_a_log_axis(limits) -> list:
    """Replace limits a log axis cannot have by ``None``, with a warning."""
    kept = []
    for limit in limits:
        if limit is not None and limit <= 0:
            warnings.warn(
                f"the limit {limit} is left out: it is not on a log axis",
                stacklevel=2,
            )
            limit = None
        kept.append(limit)
    return kept


def _plotly_range(limits, inverted: bool, log: bool) -> dict:
    """The range of a Plotly axis between ``limits``, ``None`` for an end set by the data.

    A single end is set by ``autorangeoptions``: plotly.js drops a ``range`` with one end
    when it draws the figure again to make room for the tick labels.
    """
    if None not in limits:
        inverted = limits[0] > limits[1]
    ends = limits
    if log:
        ends = [
            None if limit is None else float(np.log10(limit))
            for limit in _without_limits_off_a_log_axis(limits)
        ]
    if None not in ends:
        return dict(range=ends)
    smallest, largest = reversed(ends) if inverted else ends
    options = dict(minallowed=smallest, maxallowed=largest)
    return dict(
        autorange="reversed" if inverted else True,
        autorangeoptions=None if ends == [None, None] else options,
    )


def _plotly_axis_group(plotly_axis) -> str:
    """The name of the axis whose range a Plotly axis shares: its own if it shares none."""
    return plotly_axis.matches or plotly_axis.plotly_name.replace("axis", "")


def _set_plotly_ranges(uses, drawn_limits) -> None:
    """Set the ranges of Plotly axes, one for all axes that share it.

    ``uses`` holds, in the drawing order of Matplotlib, a Plotly axis, a subplot drawn on it,
    the name of the axis there (``"x"`` or ``"y"``), the direction of the last image of that
    subplot and, for a subplot with a sloped ``axline``, its key in the limits
    ``drawn_limits()`` returns. As in Matplotlib, a later limit replaces that of the same end,
    and an image turns the axis only while no limit is set.

    An ``axline`` ends at the range, which only Plotly knows for an end set by the data: such
    an end is taken from the canvas drawn with Matplotlib.
    """
    groups = {}
    for use in uses:
        groups.setdefault(_plotly_axis_group(use[0]), []).append(use)
    for group in groups.values():
        limits, inverted, has_image = [None, None], False, False
        for _, subplot, axis, image_inverted, _ in group:
            if image_inverted is not None and limits == [None, None]:
                inverted, has_image = image_inverted, True
            limits, inverted = subplot._own_plotly_limits(axis, limits, inverted)
        axline = next(((use[1], use[2], use[4]) for use in group if use[4]), None)
        if has_image or inverted or axline or limits != [None, None]:
            for plotly_axis in {id(use[0]): use[0] for use in group}.values():
                log = plotly_axis.type == "log"
                ends = limits
                if axline:
                    ends = _without_limits_off_a_log_axis(limits) if log else limits
                    if None in ends:
                        subplot, axis, key = axline
                        drawn = drawn_limits()[key][axis]
                        if drawn is None:
                            raise NotImplementedError(
                                "a sloped axline on a date axis is not supported by the "
                                "plotly backend; use the matplotlib or tikzfigure backend"
                            )
                        if subplot._plotext_axis_scale(axis) == "symlog":
                            drawn = subplot._symlog_transform(drawn)
                        ends = [
                            float(there) if end is None else end
                            for end, there in zip(ends, drawn, strict=True)
                        ]
                plotly_axis.update(_plotly_range(ends, inverted, log))


def _set_plotly_axis(plotly_axis, subplot, axis: str) -> None:
    """Give a Plotly axis the label, scale and ticks a subplot has for it."""

    def setting(name):
        return getattr(subplot, name.replace("?", axis, 1))

    log = subplot._plotext_axis_scale(axis) == "log"
    plotly_axis.update(
        title_text=setting("_?label") or None, showgrid=bool(subplot._grid)
    )
    if log:
        plotly_axis.type = "log"

    # Custom ticks (positions + optional labels)
    ticks, labels = setting("_?ticks"), setting("_?ticklabels")
    box_ticks = subplot._plotly_box_ticks[axis]
    if ticks is not None:
        transform = setting("_transform_scalar_?")
        plotly_axis.update(
            tickmode="array",
            tickvals=[transform(tick) for tick in ticks],
            ticktext=labels,
            tickangle=setting("_?tick_kwargs").get("rotation"),
        )
    elif labels is not None:
        label_kwargs = setting("_?ticklabel_kwargs")
        plotly_axis.update(
            tickmode="array",
            ticktext=labels,
            tickangle=label_kwargs.get("rotation"),
            tickfont={
                key: label_kwargs[key]
                for key in ("size", "color", "family")
                if key in label_kwargs
            },
        )
    elif box_ticks:
        positions, names = zip(*box_ticks, strict=True)
        plotly_axis.update(tickmode="array", tickvals=positions, ticktext=names)

    # tick_params() is the neutral place to ask for rotated or restyled tick
    # labels; translate the Matplotlib spelling into the Plotly axis properties.
    tick_params = subplot._tick_params
    if tick_params.get("axis", "both") in (axis, "both"):
        rotation = tick_params.get("labelrotation", tick_params.get("rotation"))
        for value, name in (
            (rotation, "tickangle"),
            (tick_params.get("labelsize"), "tickfont_size"),
            (tick_params.get("labelcolor"), "tickfont_color"),
            (tick_params.get("color"), "tickcolor"),
            (tick_params.get("length"), "ticklen"),
            (tick_params.get("width"), "tickwidth"),
        ):
            if value is not None:
                plotly_axis.update({name: value})


def _apply_matplotlib_customizations(fig, axes, customizations) -> None:
    """Apply declarative method calls to a Matplotlib figure and its axes."""
    if callable(customizations):
        customizations(fig, axes)
        return
    if not isinstance(customizations, Mapping):
        raise TypeError("matplotlib_customizations must be a mapping or callable")

    unknown_targets = set(customizations) - {"figure", "axes"}
    if unknown_targets:
        raise ValueError(
            "matplotlib_customizations only supports 'figure' and 'axes' targets; "
            f"got {sorted(unknown_targets)!r}"
        )

    for target, objects in (
        ("figure", (fig,)),
        ("axes", tuple(axes.flat)),
    ):
        for method_name, spec in customizations.get(target, {}).items():
            if not isinstance(method_name, str):
                raise TypeError("Matplotlib customization method names must be strings")
            if isinstance(spec, Mapping) and ("args" in spec or "kwargs" in spec):
                args = tuple(spec.get("args", ()))
                kwargs = dict(spec.get("kwargs", {}))
            elif isinstance(spec, Mapping):
                args = ()
                kwargs = dict(spec)
            elif spec is None:
                args = ()
                kwargs = {}
            else:
                args = (spec,)
                kwargs = {}

            for obj in objects:
                method = getattr(obj, method_name)
                method(*args, **kwargs)


def plot_matplotlib(tikzfigure: TikzFigure, ax, layers=None):
    """
    Plot the nodes and paths on the provided axis using Matplotlib.

    Parameters:
    - ax (matplotlib.axes.Axes): Axis on which to plot the figure.
    - layers (list): Draw only these layers. The axis limits are those of all.
    """

    drawn = [
        layer
        for label, layer in tikzfigure.layers.layers.items()
        if layers is None or label in layers
    ]
    nodes = [node for layer in drawn for node in layer.get_nodes()]
    paths = [path for layer in drawn for path in layer.get_paths()]

    for path in paths:
        x_coords = [node.x for node in path.nodes]
        y_coords = [node.y for node in path.nodes]

        # Parse path color
        path_color_spec = path.kwargs.get("color", "black")
        try:
            color = Color(path_color_spec).to_rgb()
        except ValueError as e:
            print(e)
            color = "black"

        # Parse line width
        line_width_spec = path.kwargs.get("line_width", 1)
        if isinstance(line_width_spec, str):
            match = re.match(r"([\d.]+)(pt)?", line_width_spec)
            if match:
                line_width = float(match.group(1))
            else:
                print(
                    f"Invalid line width specification: '{line_width_spec}', defaulting to 1",
                )
                line_width = 1
        else:
            line_width = float(line_width_spec)

        # Parse line style using Linestyle class
        style_spec = path.kwargs.get("style", "solid")
        linestyle = Linestyle(style_spec).to_matplotlib()

        ax.plot(
            x_coords,
            y_coords,
            color=color,
            linewidth=line_width,
            linestyle=linestyle,
            zorder=1,  # Lower z-order to place behind nodes
        )

    # Plot nodes after paths so they appear on top
    for node in nodes:
        # Determine shape and size
        shape = node.kwargs.get("shape", "circle")
        fill_color_spec = node.kwargs.get("fill", "white")
        edge_color_spec = node.kwargs.get("draw", "black")
        linewidth = float(node.kwargs.get("line_width", 1))
        size = float(node.kwargs.get("size", 1))

        # Parse colors using the Color class
        try:
            facecolor = Color(fill_color_spec).to_rgb()
        except ValueError as e:
            print(e)
            facecolor = "white"

        try:
            edgecolor = Color(edge_color_spec).to_rgb()
        except ValueError as e:
            print(e)
            edgecolor = "black"

        # Plot shapes
        if shape == "circle":
            radius = size / 2
            circle = patches.Circle(
                (node.x, node.y),
                radius,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                zorder=2,  # Higher z-order to place on top of paths
            )
            ax.add_patch(circle)
        elif shape == "rectangle":
            width = height = size
            rect = patches.Rectangle(
                (node.x - width / 2, node.y - height / 2),
                width,
                height,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                zorder=2,  # Higher z-order
            )
            ax.add_patch(rect)
        else:
            # Default to circle if shape is unknown
            radius = size / 2
            circle = patches.Circle(
                (node.x, node.y),
                radius,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                zorder=2,
            )
            ax.add_patch(circle)

        # Add text inside the shape
        if node.content:
            ax.text(
                node.x,
                node.y,
                node.content,
                ha="center",
                va="center",
                wrap=True,
                zorder=3,  # Even higher z-order for text
            )

    # Remove axes, ticks, and legend
    ax.axis("off")

    # Adjust plot limits
    all_nodes = tikzfigure.layers.get_nodes()
    if not all_nodes:
        return
    all_x = [node.x for node in all_nodes]
    all_y = [node.y for node in all_nodes]
    padding = 1  # Adjust padding as needed
    ax.set_xlim(min(all_x) - padding, max(all_x) + padding)
    ax.set_ylim(min(all_y) - padding, max(all_y) + padding)
    ax.set_aspect("equal", adjustable="datalim")
    # Matplotlib adapts the limits to the aspect when it draws, from the extent of the
    # data: that of the whole diagram, whichever layers are drawn.
    (x_min, x_max), (y_min, y_max) = ax.get_xlim(), ax.get_ylim()
    ax.dataLim.set_points(np.array([[x_min, y_min], [x_max, y_max]]))


class Canvas:
    """A figure made of one or more subplots, rendered by any backend.

    The drawing methods mirror Matplotlib's ``Axes`` API and forward their
    keyword arguments to the selected backend. Two keyword arguments are
    handled by maxplotlib itself and accepted by every drawing method:
    ``hover=`` (hover text, used by the Plotly backend, ignored elsewhere) and
    ``meta=`` (an opaque tag set as ``meta`` on Plotly traces and as ``gid``
    on Matplotlib artists, so the artists can be found by identity rather than
    by drawing order). See :class:`~maxplotlib.subfigure.line_plot.LinePlot`.
    """

    _FACET_KINDS = {
        "plot": "plot",
        "scatter": "scatter",
        "pcolormesh": "pcolormesh",
        "imshow": "add_imshow",
        "contour": "contour",
        "contourf": "contourf",
    }

    def __init__(
        self,
        nrows: int = 1,
        ncols: int = 1,
        figsize: tuple | None = None,
        caption: str | None = None,
        description: str | None = None,
        label: str | None = None,
        fontsize: int = 10,
        dpi: int | None = None,
        width: str | None = None,
        ratio: str = "golden",  # TODO Add literal
        usetex: bool | None = None,
        subplot_spacing: SubplotSpacing | None = None,
        gridspec_kw: Mapping[str, float] | None = None,
        sharex: bool | str = False,
        sharey: bool | str = False,
    ):
        """
        Initialize the Canvas class for multiple subplots.

        Parameters:
        nrows (int): Number of subplot rows. Default is 1.
        ncols (int): Number of subplot columns. Default is 1.
        figsize (tuple): Figure size.
        caption (str): Caption for the figure: the Matplotlib figure carries it as
            ``fig.caption``, the Plotly figure as ``layout.meta["caption"]``, and a
            web figure as its title (the caption the docs page shows).
        description (str): Description for the figure.
        label (str): Label for the figure.
        fontsize (int): Font size. Default is 10.
        dpi (int | None): Optional export/render DPI override.
        width (str | None): Optional figure width, e.g. "7cm".
        ratio (str): Aspect ratio. Default is "golden".
        usetex (bool | None): Default text.usetex behavior for this canvas.
            If None, read from MAXPLOTLIB_USETEX environment variable.
        subplot_spacing (SubplotSpacing): Typed subplot spacing.
            Default is SubplotSpacing(wspace=0.08, hspace=0.1).
        gridspec_kw (Mapping[str, float]): Optional matplotlib gridspec kwargs.
            Kept for compatibility with existing code.
        sharex, sharey (bool | str): Share the x or y axis between subplots,
            as in ``matplotlib.pyplot.subplots``: ``True`` or ``"all"`` (every
            subplot), ``"col"`` (each column), ``"row"`` (each row), ``False``
            or ``"none"``. Shared axes have the same limits, and only the
            outer subplots carry tick labels. The Matplotlib, TikZ and Plotly
            backends share; the terminal backend draws each subplot alone.
        """
        self._sharex = _share_mode(sharex, "sharex")
        self._sharey = _share_mode(sharey, "sharey")

        self._nrows = nrows
        self._ncols = ncols
        self._figsize = figsize
        self._caption = caption
        self._description = description
        self._label = label
        self._fontsize = fontsize
        self._dpi = dpi
        self._width = width
        self._ratio = ratio
        self._usetex = (
            _parse_bool_env_var("MAXPLOTLIB_USETEX", default=False)
            if usetex is None
            else usetex
        )
        if subplot_spacing is not None and gridspec_kw is not None:
            raise ValueError("Pass either subplot_spacing or gridspec_kw, not both.")
        if subplot_spacing is None and gridspec_kw is None:
            subplot_spacing = SubplotSpacing()
        if subplot_spacing is not None:
            self._gridspec_kw = subplot_spacing.to_gridspec_kw()
        else:
            self._gridspec_kw = dict(gridspec_kw)
        self._plotted = False
        self._matplotlib_fig = None
        self._matplotlib_axes = None
        self._plotext_figure = None
        self._plotly_fig = None
        self._suptitle: str | None = None
        self._suptitle_kwargs: dict = {}
        self._supxlabel: str | None = None
        self._supxlabel_kwargs: dict = {}
        self._supylabel: str | None = None
        self._supylabel_kwargs: dict = {}
        self._subplots_adjust_kwargs: dict = {}
        self._tight_layout_kwargs: dict | None = None
        self._hide_empty_subplots = False
        # Set by Canvas.facet: merge Plotly legend entries across subplots and
        # leave room for the figure title above the subplot titles.
        self._facet = False
        self._set_tight_layout = None
        self._align_labels = False
        self._align_titles = False
        self._align_xlabels = False
        self._align_ylabels = False
        self._autofmt_xdate_kwargs: dict | None = None
        self._barmode: str | None = None

        # Dictionary to store lines for each subplot
        # Key: (row, col), Value: list of lines with their data and kwargs
        self._subplots = {}
        self._twinx_subplots = {}
        self._twiny_subplots = {}
        self._matplotlib_twin_axes = {}
        self._matplotlib_twiny_axes = {}
        self._num_subplots = 0

        self._subplot_matrix = [[None] * self.ncols for _ in range(self.nrows)]

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_matplotlib(
        cls, source, *, strict=False, trusted=False, fallback="native", **canvas_kwargs
    ):
        """Snapshot a Matplotlib figure, axes, or rectangular axes array.

        Portable geometry becomes independent plot entries. With the default
        ``fallback="native"``, other built-in artists retain detached native
        geometry for Matplotlib, including transforms and decorations. These
        entries reject rendering on backends that cannot represent them.
        ``fallback="skip"`` instead warns about unsupported artists;
        ``fallback="raster"`` explicitly flattens the selection into an image.

        ``strict=True`` raises on import losses; it does not promise identical
        output on every backend. ``canvas.import_report`` contains artist
        identities, severities, representations and backend restrictions.

        Paths, pickle bytes and binary streams require ``trusted=True`` before
        reading: unpickling can execute arbitrary code. Serialized figures are
        only suitable for trusted producers and matching Matplotlib versions.
        ``canvas_kwargs`` override figure defaults. Two-dimensional input
        arrays define their own slot order; other inputs preserve source layout.
        """
        from maxplotlib.backends.matplotlib.importer import import_matplotlib

        return import_matplotlib(
            cls,
            source,
            strict=strict,
            trusted=trusted,
            fallback=fallback,
            **canvas_kwargs,
        )

    @classmethod
    def subplots(
        cls,
        nrows: int = 1,
        ncols: int = 1,
        squeeze: bool = True,
        wspace: float | None = None,
        hspace: float | None = None,
        **canvas_kwargs,
    ):
        """
        Create a Canvas pre-filled with LinePlot subplots, mirroring
        ``matplotlib.pyplot.subplots()``.

        Parameters:
        nrows, ncols (int): Grid dimensions.
        squeeze (bool): If True, return a single subplot instead of a 1-element
            list when the grid is 1×1 or when one dimension is 1.
        wspace, hspace (float): Convenience subplot spacing arguments.
            These map to matplotlib gridspec spacing values.
        **canvas_kwargs: Forwarded to the Canvas constructor, among them
            ``sharex`` and ``sharey``.

        Returns:
        (canvas, axes): A tuple of the Canvas and either a single LinePlot,
            a flat list (when one dimension is 1 and squeeze=True), or a
            2-D list of LinePlots.

        Examples:
        >>> canvas, ax = Canvas.subplots()
        >>> canvas, (ax1, ax2) = Canvas.subplots(ncols=2)
        >>> canvas, axes = Canvas.subplots(nrows=2, ncols=2)  # axes[row][col]
        >>> canvas, (top, bottom) = Canvas.subplots(nrows=2, sharex=True)
        """
        spacing_given = wspace is not None or hspace is not None
        if spacing_given and (
            "subplot_spacing" in canvas_kwargs or "gridspec_kw" in canvas_kwargs
        ):
            raise ValueError(
                "Use either wspace/hspace or subplot_spacing/gridspec_kw, not both."
            )
        if spacing_given:
            canvas_kwargs["subplot_spacing"] = SubplotSpacing(
                wspace=0.08 if wspace is None else wspace,
                hspace=0.1 if hspace is None else hspace,
            )

        canvas = cls(nrows=nrows, ncols=ncols, **canvas_kwargs)
        axes = [
            [canvas.add_subplot(row=r, col=c) for c in range(ncols)]
            for r in range(nrows)
        ]
        if squeeze:
            if nrows == 1 and ncols == 1:
                return canvas, axes[0][0]
            if nrows == 1:
                return canvas, axes[0]
            if ncols == 1:
                return canvas, [row[0] for row in axes]
        return canvas, axes

    @classmethod
    def facet(
        cls,
        da,
        col=None,
        row=None,
        col_wrap: int | None = None,
        kind: str = "pcolormesh",
        sharey: bool = True,
        canvas_kwargs: dict | None = None,
        **kwargs,
    ):
        """
        Create a Canvas with one subplot per value of a DataArray dimension.

        Parameters:
        da (xarray.DataArray): The data. After removing ``col``/``row``, it
            must have the dimensions ``kind`` needs: 1-D for ``"plot"`` and
            ``"scatter"`` (2-D with ``hue=``), 2-D for the others.
        col, row (str): Dimensions to lay out across columns and rows.
        col_wrap (int): Wrap a ``col`` facet after this many columns.
        kind (str): ``"plot"``, ``"scatter"``, ``"pcolormesh"``, ``"imshow"``,
            ``"contour"`` or ``"contourf"``.
        sharey (bool): For ``"plot"``/``"scatter"``, give every subplot the
            value range of the whole array (on the x-axis with ``ycoord=``).
            With ``False`` each subplot scales its own axis and keeps its y
            tick labels.
        canvas_kwargs (dict): Forwarded to the Canvas constructor.
        **kwargs: Forwarded to each subplot's ``kind`` method.

        Color-mapped kinds share one color scale (``vmin``/``vmax`` default to
        the data range, and contour levels are shared) and one colorbar for
        the whole figure, which ``add_colorbar=False`` turns off. Axis and
        tick labels are kept on the outer subplots only. Each subplot is
        titled with the coordinate values that differ between subplots, and
        the figure with the ones they share.

        Returns:
        (canvas, axes): The Canvas and a 2-D list of LinePlots, with ``None``
            where a wrapped grid has no subplot.

        Examples:
        >>> canvas, axes = Canvas.facet(da, col="t", col_wrap=3)
        >>> canvas, axes = Canvas.facet(da, row="species", kind="plot")
        """
        if not xarray_support.is_dataarray(da):
            raise TypeError("facet() needs an xarray.DataArray")
        if kind not in cls._FACET_KINDS:
            raise ValueError(
                f"kind must be one of {sorted(cls._FACET_KINDS)}, got {kind!r}"
            )
        if col is None and row is None:
            raise ValueError("facet() needs col= and/or row=")
        if col == row:
            raise ValueError("col and row must be different dimensions")
        for dim in (col, row):
            if dim is not None and dim not in da.dims:
                raise ValueError(f"{dim!r} is not a dimension of {da.dims}")
        if col_wrap is not None and (col is None or row is not None):
            raise ValueError("col_wrap= needs col= and no row=")

        ncol_values = da.sizes[col] if col is not None else 1
        nrow_values = da.sizes[row] if row is not None else 1
        if col_wrap is not None:
            ncols = max(1, min(col_wrap, ncol_values))
            nrows = -(-ncol_values // ncols)
            panels = [(j // ncols, j % ncols, {col: j}) for j in range(ncol_values)]
        else:
            ncols, nrows = ncol_values, nrow_values
            panels = [
                (i, j, {d: k for d, k in ((row, i), (col, j)) if d is not None})
                for i in range(nrows)
                for j in range(ncols)
            ]

        mapped = kind not in ("plot", "scatter")
        sharey = sharey or mapped
        add_colorbar = kwargs.pop("add_colorbar", kind != "contour")
        values = xarray_support.magnitude(da)
        if mapped:
            # Shared limits for every panel, with xarray's color defaults.
            xarray_support.color_limits(values, kwargs)
            kwargs.setdefault("vmin", float(np.nanmin(values)))
            kwargs.setdefault("vmax", float(np.nanmax(values)))
            if kind in ("contour", "contourf") and "levels" not in kwargs:
                from matplotlib.ticker import MaxNLocator

                kwargs["levels"] = MaxNLocator(10).tick_values(
                    kwargs["vmin"], kwargs["vmax"]
                )
            # One colorbar for the figure, added below; "colorbar" hides the
            # per-trace scale Plotly would otherwise show.
            kwargs["add_colorbar"] = False
            kwargs["colorbar"] = False

        canvas_kwargs = dict(canvas_kwargs or {})
        if not {"subplot_spacing", "gridspec_kw"} & canvas_kwargs.keys():
            canvas_kwargs["subplot_spacing"] = SubplotSpacing(
                wspace=0.1 if sharey else 0.3, hspace=0.3
            )
        canvas = cls(nrows=nrows, ncols=ncols, **canvas_kwargs)
        canvas._hide_empty_subplots = True
        canvas._facet = True
        # Coordinates shared by every panel go in the figure title, so the
        # panel titles only show what differs between them.
        common = [name for name, coord in da.coords.items() if coord.ndim == 0]
        common_title = xarray_support.title(da)
        if common_title:
            canvas.suptitle(common_title)
        axes = [[None] * ncols for _ in range(nrows)]
        method = cls._FACET_KINDS[kind]
        for r, c, selection in panels:
            subplot = canvas.add_subplot(row=r, col=c)
            panel = da.isel(selection)
            subplot.set_title(
                xarray_support.title(panel, exclude=common)
                or ", ".join(f"{dim} = {index}" for dim, index in selection.items())
            )
            getattr(subplot, method)(panel, **kwargs)
            axes[r][c] = subplot

        vertical = "ycoord" in kwargs
        if not mapped and sharey:
            low, high = float(np.nanmin(values)), float(np.nanmax(values))
            margin = 0.05 * (high - low)
        for r, c, _ in panels:
            subplot = axes[r][c]
            tick_params = {}
            if r + 1 < nrows and axes[r + 1][c] is not None:
                subplot._xlabel = None
                tick_params["labelbottom"] = False
            if c > 0 and sharey:
                subplot._ylabel = None
                tick_params["labelleft"] = False
            if tick_params:
                subplot.tick_params(**tick_params)
            if not mapped and sharey and vertical:
                subplot.set_xlim(low - margin, high + margin)
            elif not mapped and sharey:
                subplot.set_ylim(low - margin, high + margin)
            if (r, c) != panels[0][:2]:
                subplot._legend = False
        if mapped and add_colorbar:
            first = axes[panels[0][0]][panels[0][1]]
            first._add(
                {
                    "label": xarray_support.value_label(da),
                    "layer": 0,
                    "plot_type": "colorbar",
                    "kwargs": {},
                    "span_figure": True,
                },
                0,
            )
        return canvas, axes

    @property
    def _subplot_dict(self):
        return self._subplots

    @property
    def layers(self):
        """The layers of all subplots: numbers by their value, then names as added."""
        layers = []
        for (row, col), subplot in self._subplot_dict.items():
            if isinstance(subplot, TikzFigure):
                layers.extend(subplot.layers.layers)
            else:
                layers.extend(subplot.layers)
            twin_subplot = self._twinx_subplots.get((row, col))
            if twin_subplot is not None:
                layers.extend(twin_subplot.layers)
            twin_subplot = self._twiny_subplots.get((row, col))
            if twin_subplot is not None:
                layers.extend(twin_subplot.layers)
        layers = list(dict.fromkeys(layers))
        numbers = [layer for layer in layers if isinstance(layer, Real)]
        return sorted(numbers) + [layer for layer in layers if layer not in numbers]

    def generate_new_rowcol(self, row, col):
        if row is None:
            for irow in range(self.nrows):
                has_none = any(item is None for item in self._subplot_matrix[irow])
                if has_none:
                    row = irow
                    break
        assert row is not None, "Not enough rows!"

        if col is None:
            for icol in range(self.ncols):
                if self._subplot_matrix[row][icol] is None:
                    col = icol
                    break
        assert col is not None, "Not enough columns!"
        return row, col

    def add_line(
        self,
        x,
        y,
        fmt=None,
        layer=0,
        subplot: LinePlot | None = None,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        if row is not None and col is not None:
            try:
                subplot = self._subplot_matrix[row][col]
            except KeyError:
                raise ValueError("Invalid subplot position.")
        else:
            row, col = 0, 0
            subplot = self._subplot_matrix[row][col]

        if subplot is None:
            row, col = self.generate_new_rowcol(row, col)
            subplot = self.add_subplot(col=col, row=row)

        subplot.add_line(
            x,
            y,
            fmt,
            layer=layer,
            **kwargs,
        )

    def plot_many(
        self,
        series,
        labels=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add several lines to the canvas and return the canvas.

        ``series`` is an iterable of ``(x, y)`` pairs. Shared line keyword
        arguments are passed through ``kwargs``; individual labels can be
        supplied with ``labels``.
        """
        if labels is not None:
            labels = list(labels)
        count = 0
        for index, values in enumerate(series):
            count += 1
            try:
                x, y = values
            except (TypeError, ValueError) as exc:
                raise ValueError("each series entry must be an (x, y) pair") from exc
            line_kwargs = dict(kwargs)
            if labels is not None:
                if index >= len(labels):
                    raise ValueError("labels must contain one label per series")
                line_kwargs["label"] = labels[index]
            self.add_line(
                x,
                y,
                layer=layer,
                row=row,
                col=col,
                **line_kwargs,
            )
        if labels is not None and len(labels) != count:
            raise ValueError("labels must contain one label per series")
        return self

    def _get_or_create_subplot(self, row, col):
        """Return the subplot at (row, col), creating it if needed."""
        if row is not None and col is not None:
            try:
                sp = self._subplot_matrix[row][col]
            except (IndexError, KeyError):
                raise ValueError("Invalid subplot position.")
        else:
            row, col = 0, 0
            sp = self._subplot_matrix[row][col]
        if sp is None:
            row, col = self.generate_new_rowcol(row, col)
            sp = self.add_subplot(col=col, row=row)
        return sp

    def scatter(
        self,
        x,
        y=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """
        Add a scatter plot to the canvas (matplotlib-style convenience method).

        Parameters:
        x (array-like): X-axis data.
        y (array-like): Y-axis data.
        layer (int): Layer index (default 0).
        row, col (int): Subplot position (default top-left).
        **kwargs: Forwarded to the backend (e.g., color, marker, s, label).

        ``scatter(da)`` accepts an ``xarray.DataArray`` like ``plot(da)``.
        """
        sp = self._get_or_create_subplot(row, col)
        sp.scatter(x, y, layer=layer, **kwargs)

    def bar(
        self,
        x,
        height,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """
        Add a bar chart to the canvas (matplotlib-style convenience method).

        Parameters:
        x (array-like): X positions of the bars.
        height (array-like): Heights of the bars.
        layer (int): Layer index (default 0).
        row, col (int): Subplot position (default top-left).
        **kwargs: Forwarded to the backend (e.g., color, width, bottom,
            alpha, edgecolor, label). ``bottom`` stacks the bars on every
            backend.
        """
        sp = self._get_or_create_subplot(row, col)
        sp.bar(x, height, layer=layer, **kwargs)

    def barh(
        self,
        y,
        width,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a horizontal bar chart to a subplot."""
        self._get_or_create_subplot(row, col).barh(y, width, layer=layer, **kwargs)

    def hist(
        self,
        x,
        bins=10,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a histogram to a subplot."""
        self._get_or_create_subplot(row, col).hist(x, bins=bins, layer=layer, **kwargs)

    def step(
        self, x, y, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Add a step plot to a subplot."""
        self._get_or_create_subplot(row, col).step(x, y, layer=layer, **kwargs)

    def stairs(
        self,
        values,
        edges=None,
        baseline=0,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a stairs plot to a subplot."""
        self._get_or_create_subplot(row, col).stairs(
            values, edges=edges, baseline=baseline, layer=layer, **kwargs
        )

    def broken_barh(
        self,
        xranges,
        yrange,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add broken horizontal bars to a subplot."""
        self._get_or_create_subplot(row, col).broken_barh(
            xranges, yrange, layer=layer, **kwargs
        )

    def pie(self, x, layer=0, row: int | None = None, col: int | None = None, **kwargs):
        """Add a pie chart to a subplot."""
        self._get_or_create_subplot(row, col).pie(x, layer=layer, **kwargs)

    def bar_label(self, row: int | None = None, col: int | None = None, **kwargs):
        """Add labels to bar containers in the Matplotlib backend."""
        self._get_or_create_subplot(row, col).bar_label(**kwargs)

    def fill(self, *args, layer=0, row=None, col=None, **kwargs):
        """Fill one or more polygonal regions on a subplot."""
        self._get_or_create_subplot(row, col).fill(*args, layer=layer, **kwargs)

    def semilogx(self, x, y, layer=0, row=None, col=None, **kwargs):
        """Add a line with a logarithmic x-axis."""
        self._get_or_create_subplot(row, col).semilogx(x, y, layer=layer, **kwargs)

    def semilogy(self, x, y, layer=0, row=None, col=None, **kwargs):
        """Add a line with a logarithmic y-axis."""
        self._get_or_create_subplot(row, col).semilogy(x, y, layer=layer, **kwargs)

    def loglog(self, x, y, layer=0, row=None, col=None, **kwargs):
        """Add a line with logarithmic x- and y-axes."""
        self._get_or_create_subplot(row, col).loglog(x, y, layer=layer, **kwargs)

    def axis(self, *args, row=None, col=None, **kwargs):
        """Set Matplotlib-style axis limits or modes."""
        self._get_or_create_subplot(row, col).axis(*args, **kwargs)

    def autoscale(self, enable=True, axis="both", tight=None, row=None, col=None):
        """Configure autoscaling for a subplot."""
        self._get_or_create_subplot(row, col).autoscale(enable, axis, tight)

    def autoscale_view(self, tight=None, scalex=True, scaley=True, row=None, col=None):
        """Configure view-limit autoscaling for a subplot."""
        self._get_or_create_subplot(row, col).autoscale_view(tight, scalex, scaley)

    def relim(self, visible_only=False, row=None, col=None):
        """Recompute a subplot's data limits."""
        self._get_or_create_subplot(row, col).relim(visible_only)

    def set_box_aspect(self, aspect, row=None, col=None):
        """Set the physical height-to-width ratio of a subplot."""
        self._get_or_create_subplot(row, col).set_box_aspect(aspect)

    def set_aspect(self, aspect, row=None, col=None):
        """Set the data aspect ratio of a subplot."""
        self._get_or_create_subplot(row, col).set_aspect(aspect)

    def secondary_xaxis(
        self, location="top", functions=None, row=None, col=None, **kwargs
    ):
        """Configure a secondary x-axis for a subplot."""
        self._get_or_create_subplot(row, col).secondary_xaxis(
            location, functions, **kwargs
        )

    def secondary_yaxis(
        self, location="right", functions=None, row=None, col=None, **kwargs
    ):
        """Configure a secondary y-axis for a subplot."""
        self._get_or_create_subplot(row, col).secondary_yaxis(
            location, functions, **kwargs
        )

    def clabel(self, row: int | None = None, col: int | None = None, **kwargs):
        """Label contour levels in a subplot."""
        self._get_or_create_subplot(row, col).clabel(**kwargs)

    def set_rasterization_zorder(
        self, z, row: int | None = None, col: int | None = None
    ):
        """Rasterize Matplotlib artists below the given z-order."""
        self._get_or_create_subplot(row, col).set_rasterization_zorder(z)

    def stem(
        self, x, y, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Add a stem plot to a subplot."""
        self._get_or_create_subplot(row, col).stem(x, y, layer=layer, **kwargs)

    def stackplot(
        self, x, *ys, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Add a stacked area plot to a subplot."""
        self._get_or_create_subplot(row, col).stackplot(x, *ys, layer=layer, **kwargs)

    def boxplot(
        self, x, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Add a box-and-whisker plot to a subplot."""
        self._get_or_create_subplot(row, col).boxplot(x, layer=layer, **kwargs)

    def violinplot(
        self,
        dataset,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a violin plot to a subplot."""
        self._get_or_create_subplot(row, col).violinplot(dataset, layer=layer, **kwargs)

    def eventplot(
        self,
        positions,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add an event/rug plot to a subplot."""
        self._get_or_create_subplot(row, col).eventplot(
            positions, layer=layer, **kwargs
        )

    def contour(
        self,
        x,
        y=None,
        z=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add contour lines to a subplot; ``contour(da)`` takes a DataArray."""
        self._get_or_create_subplot(row, col).contour(x, y, z, layer=layer, **kwargs)

    def contourf(
        self,
        x,
        y=None,
        z=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add filled contours to a subplot; ``contourf(da)`` takes a DataArray."""
        self._get_or_create_subplot(row, col).contourf(x, y, z, layer=layer, **kwargs)

    def pcolormesh(
        self,
        x,
        y=None,
        z=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a pseudocolor mesh to a subplot.

        ``pcolormesh(da)`` accepts a 2-D ``xarray.DataArray``; see
        :meth:`LinePlot.pcolormesh`.
        """
        self._get_or_create_subplot(row, col).pcolormesh(x, y, z, layer=layer, **kwargs)

    def hexbin(
        self,
        x,
        y,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a hexagonal density plot to a subplot."""
        self._get_or_create_subplot(row, col).hexbin(x, y, layer=layer, **kwargs)

    def matshow(
        self, data, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Display a matrix with matrix-oriented axes."""
        self._get_or_create_subplot(row, col).matshow(data, layer=layer, **kwargs)

    def quiver(
        self,
        x,
        y,
        u,
        v,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a vector field to a subplot."""
        self._get_or_create_subplot(row, col).quiver(x, y, u, v, layer=layer, **kwargs)

    def triplot(
        self,
        x,
        y,
        triangles=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add an unstructured triangular grid to a subplot."""
        self._get_or_create_subplot(row, col).triplot(
            x, y, triangles=triangles, layer=layer, **kwargs
        )

    def tripcolor(
        self,
        x,
        y,
        c,
        triangles=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add colored unstructured triangles to a subplot."""
        self._get_or_create_subplot(row, col).tripcolor(
            x, y, c, triangles=triangles, layer=layer, **kwargs
        )

    def tricontour(
        self,
        x,
        y,
        z,
        triangles=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add unstructured contour lines to a subplot."""
        self._get_or_create_subplot(row, col).tricontour(
            x, y, z, triangles=triangles, layer=layer, **kwargs
        )

    def tricontourf(
        self,
        x,
        y,
        z,
        triangles=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add filled unstructured contours to a subplot."""
        self._get_or_create_subplot(row, col).tricontourf(
            x, y, z, triangles=triangles, layer=layer, **kwargs
        )

    def streamplot(
        self,
        x,
        y,
        u,
        v,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add streamlines for a vector field to a subplot."""
        self._get_or_create_subplot(row, col).streamplot(
            x, y, u, v, layer=layer, **kwargs
        )

    def pcolor(
        self,
        x,
        y,
        z,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a pseudocolor plot to a subplot."""
        self._get_or_create_subplot(row, col).pcolor(x, y, z, layer=layer, **kwargs)

    def pcolorfast(
        self,
        x,
        y,
        z,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a fast pseudocolor plot to a subplot."""
        self._get_or_create_subplot(row, col).pcolorfast(x, y, z, layer=layer, **kwargs)

    def spy(
        self,
        matrix,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Visualize a matrix sparsity pattern in a subplot."""
        self._get_or_create_subplot(row, col).spy(matrix, layer=layer, **kwargs)

    def table(
        self,
        cellText=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a table annotation to a subplot."""
        self._get_or_create_subplot(row, col).table(
            cellText=cellText, layer=layer, **kwargs
        )

    def add_table(self, cellText=None, layer=0, row=None, col=None, **kwargs):
        """Matplotlib-style alias for ``table``."""
        self._get_or_create_subplot(row, col).add_table(
            cellText=cellText, layer=layer, **kwargs
        )

    def add_caption(self, caption):
        """Set the figure caption."""
        self._caption = caption

    def gantt(
        self,
        tasks,
        start_times,
        durations,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """
        Add a Gantt chart to the canvas (matplotlib-style convenience method).

        Parameters:
        tasks (array-like): Task names or labels (y-axis).
        start_times (array-like): Start times for each task (x-axis).
        durations (array-like): Duration of each task.
        layer (int): Layer index (default 0).
        row, col (int): Subplot position (default top-left).
        **kwargs: Forwarded to the backend (e.g., color, alpha, edgecolor, label).
        """
        sp = self._get_or_create_subplot(row, col)
        sp.gantt(tasks, start_times, durations, layer=layer, **kwargs)

    def flame_chart(
        self,
        labels,
        parents,
        values,
        start_times=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """
        Add a flame chart to the canvas (matplotlib-style convenience method).

        Parameters:
        labels (array-like): Labels for each stack frame/function.
        parents (array-like): Parent indices for each frame (None for root, or index of parent).
        values (array-like): Duration/sample count for each frame.
        start_times (array-like, optional): Start times for each frame. If None, computed from hierarchy.
        layer (int): Layer index (default 0).
        row, col (int): Subplot position (default top-left).
        **kwargs: Forwarded to the backend (e.g., colormap, colors,
            edgecolor, label). ``colormap`` accepts a Matplotlib colormap name
            or a Plotly colorscale name on either backend; ``colors`` sets an
            explicit color per frame.
        """
        sp = self._get_or_create_subplot(row, col)
        sp.flame_chart(
            labels, parents, values, start_times=start_times, layer=layer, **kwargs
        )

    def set_xlabel(
        self,
        label: str,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Set the x-axis label and text properties for a subplot."""
        self._get_or_create_subplot(row, col).set_xlabel(label, **kwargs)

    def set_ylabel(
        self,
        label: str,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Set the y-axis label and text properties for a subplot."""
        self._get_or_create_subplot(row, col).set_ylabel(label, **kwargs)

    def set_title(
        self,
        title: str,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Set the title and text properties for a subplot."""
        self._get_or_create_subplot(row, col).set_title(title, **kwargs)

    def configure(
        self,
        *,
        title=None,
        xlabel=None,
        ylabel=None,
        grid=None,
        facecolor=None,
        axisbelow=None,
        margins=None,
        xscale=None,
        yscale=None,
        xlim=None,
        ylim=None,
        tight_layout=False,
        row: int | None = None,
        col: int | None = None,
    ):
        """Apply common figure and axis settings, returning the canvas.

        ``title``, ``xlabel``, and ``ylabel`` are figure-level settings. Axis
        settings are applied to the selected subplot, or the default subplot
        when ``row`` and ``col`` are omitted. Use ``tight_layout=True`` for a
        final layout pass before rendering.
        """
        if title is not None:
            self.suptitle(title)
        if xlabel is not None:
            self.supxlabel(xlabel)
        if ylabel is not None:
            self.supylabel(ylabel)
        if grid is not None:
            self.set_grid(grid, row=row, col=col)
        if facecolor is not None:
            self.set_facecolor(facecolor, row=row, col=col)
        if axisbelow is not None:
            self.set_axisbelow(axisbelow, row=row, col=col)
        if margins is not None:
            if isinstance(margins, dict):
                self.margins(row=row, col=col, **margins)
            else:
                self.margins(margins, row=row, col=col)
        if xscale is not None:
            self.set_xscale(xscale, row=row, col=col)
        if yscale is not None:
            self.set_yscale(yscale, row=row, col=col)
        if xlim is not None:
            self.set_xlim(*xlim, row=row, col=col)
        if ylim is not None:
            self.set_ylim(*ylim, row=row, col=col)
        if tight_layout:
            self.tight_layout()
        return self

    def set_barmode(self, mode: str | None):
        """Set how overlapping bars are arranged in the Plotly backend.

        ``mode`` is one of Plotly's ``"group"``, ``"overlay"``, ``"stack"``
        or ``"relative"``, or ``None`` to let maxplotlib decide. By default
        the canvas uses ``"overlay"`` whenever any bar positions itself with
        an explicit base (``bottom=``/``left=``, Gantt rows, flame frames),
        because Plotly's default grouping would re-offset those bars away
        from the positions the caller asked for. Ignored by the other
        backends, which have no equivalent layout-level setting.
        """
        self._barmode = mode
        return self

    @property
    def barmode(self):
        return self._barmode

    def set_xlim(
        self, left=None, right=None, row: int | None = None, col: int | None = None
    ):
        """Set the x-axis limits for a subplot (default top-left)."""
        self._get_or_create_subplot(row, col).set_xlim(left, right)

    def set_ylim(
        self, bottom=None, top=None, row: int | None = None, col: int | None = None
    ):
        """Set the y-axis limits for a subplot (default top-left)."""
        self._get_or_create_subplot(row, col).set_ylim(bottom, top)

    def set_grid(
        self, visible: bool = True, row: int | None = None, col: int | None = None
    ):
        """Show or hide the grid for a subplot (default top-left)."""
        self._get_or_create_subplot(row, col).set_grid(visible)

    def set_legend(
        self,
        visible: bool = True,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Show or hide the legend for a subplot (default top-left).

        ``**kwargs`` are forwarded to ``ax.legend()`` on Matplotlib; ``loc``,
        ``title``, ``fontsize`` and ``ncol``/``ncols`` are also translated for
        the Plotly backend's legend.
        """
        self._get_or_create_subplot(row, col).set_legend(visible, **kwargs)

    def legend(self, row=None, col=None, **kwargs):
        """Show the legend of a subplot, as Matplotlib's ``Axes.legend``."""
        self._get_or_create_subplot(row, col).legend(**kwargs)

    def tick_params(self, row: int | None = None, col: int | None = None, **kwargs):
        """Configure major/minor tick appearance for a subplot."""
        self._get_or_create_subplot(row, col).tick_params(**kwargs)

    def set_xscale(
        self, scale: str, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Set x-axis scale ('linear', 'log', 'symlog') for a subplot.

        ``kwargs`` are Matplotlib's options of the scale, e.g. ``linthresh``.
        """
        self._get_or_create_subplot(row, col).set_xscale(scale, **kwargs)

    def set_yscale(
        self, scale: str, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Set y-axis scale ('linear', 'log', 'symlog') for a subplot.

        ``kwargs`` are Matplotlib's options of the scale, e.g. ``linthresh``.
        """
        self._get_or_create_subplot(row, col).set_yscale(scale, **kwargs)

    def set_axis_off(self, row: int | None = None, col: int | None = None):
        """Hide the axis frame, ticks, and labels for a subplot."""
        self._get_or_create_subplot(row, col).set_axis_off()

    def set_axis_on(self, row: int | None = None, col: int | None = None):
        """Show the axis frame, ticks, and labels for a subplot."""
        self._get_or_create_subplot(row, col).set_axis_on()

    def set_axisbelow(self, state=True, row: int | None = None, col: int | None = None):
        """Set whether gridlines and ticks are drawn below plot data."""
        self._get_or_create_subplot(row, col).set_axisbelow(state)

    def set_facecolor(self, color, row: int | None = None, col: int | None = None):
        """Set a subplot's background color."""
        self._get_or_create_subplot(row, col).set_facecolor(color)

    def set_fc(self, color, row=None, col=None):
        self._get_or_create_subplot(row, col).set_fc(color)

    def set_adjustable(self, adjustable, row=None, col=None):
        self._get_or_create_subplot(row, col).set_adjustable(adjustable)

    def set_anchor(self, anchor, row=None, col=None):
        self._get_or_create_subplot(row, col).set_anchor(anchor)

    def set(self, row=None, col=None, **kwargs):
        return self._get_or_create_subplot(row, col).set(**kwargs)

    def update(self, kwargs, row=None, col=None):
        return self._get_or_create_subplot(row, col).update(kwargs)

    def xaxis_inverted(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).xaxis_inverted()

    def yaxis_inverted(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).yaxis_inverted()

    def set_frame_on(self, state=True, row=None, col=None):
        self._get_or_create_subplot(row, col).set_frame_on(state)

    def set_visible(self, state=True, row=None, col=None):
        self._get_or_create_subplot(row, col).set_visible(state)

    def set_alpha(self, alpha, row=None, col=None):
        self._get_or_create_subplot(row, col).set_alpha(alpha)

    def set_zorder(self, zorder, row=None, col=None):
        self._get_or_create_subplot(row, col).set_zorder(zorder)

    def set_rasterized(self, rasterized=True, row=None, col=None):
        self._get_or_create_subplot(row, col).set_rasterized(rasterized)

    def set_autoscale_on(self, enable=True, row=None, col=None):
        self._get_or_create_subplot(row, col).set_autoscale_on(enable)

    def set_autoscalex_on(self, enable=True, row=None, col=None):
        self._get_or_create_subplot(row, col).set_autoscalex_on(enable)

    def set_autoscaley_on(self, enable=True, row=None, col=None):
        self._get_or_create_subplot(row, col).set_autoscaley_on(enable)

    def set_xbound(self, lower=None, upper=None, row=None, col=None):
        self._get_or_create_subplot(row, col).set_xbound(lower, upper)

    def set_ybound(self, lower=None, upper=None, row=None, col=None):
        self._get_or_create_subplot(row, col).set_ybound(lower, upper)

    def set_xmargin(self, margin, row=None, col=None):
        self._get_or_create_subplot(row, col).set_xmargin(margin)

    def set_ymargin(self, margin, row=None, col=None):
        self._get_or_create_subplot(row, col).set_ymargin(margin)

    def get_adjustable(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_adjustable()

    def get_anchor(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_anchor()

    def get_alpha(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_alpha()

    def get_box_aspect(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_box_aspect()

    def get_facecolor(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_facecolor()

    def get_frame_on(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_frame_on()

    def get_legend(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_legend()

    def get_rasterization_zorder(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_rasterization_zorder()

    def get_rasterized(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_rasterized()

    def get_visible(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_visible()

    def get_zorder(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_zorder()

    def get_xbound(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_xbound()

    def get_ybound(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_ybound()

    def get_xmargin(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_xmargin()

    def get_ymargin(self, row=None, col=None):
        return self._get_or_create_subplot(row, col).get_ymargin()

    def margins(self, *args, row: int | None = None, col: int | None = None, **kwargs):
        """Set x/y data margins for a subplot."""
        self._get_or_create_subplot(row, col).margins(*args, **kwargs)

    def invert_xaxis(self, row: int | None = None, col: int | None = None):
        """Invert a subplot's x-axis."""
        self._get_or_create_subplot(row, col).invert_xaxis()

    def invert_yaxis(self, row: int | None = None, col: int | None = None):
        """Invert a subplot's y-axis."""
        self._get_or_create_subplot(row, col).invert_yaxis()

    def minorticks_on(self, row: int | None = None, col: int | None = None):
        """Enable minor ticks for a subplot."""
        self._get_or_create_subplot(row, col).minorticks_on()

    def minorticks_off(self, row: int | None = None, col: int | None = None):
        """Disable minor ticks for a subplot."""
        self._get_or_create_subplot(row, col).minorticks_off()

    def locator_params(self, row: int | None = None, col: int | None = None, **kwargs):
        """Set axis locator parameters for a subplot."""
        self._get_or_create_subplot(row, col).locator_params(**kwargs)

    def ticklabel_format(
        self, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Configure numeric tick-label formatting for a subplot."""
        self._get_or_create_subplot(row, col).ticklabel_format(**kwargs)

    def set_xticks(
        self,
        ticks,
        labels=None,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Set x-axis ticks and optional label properties for a subplot."""
        self._get_or_create_subplot(row, col).set_xticks(ticks, labels, **kwargs)

    def set_yticks(
        self,
        ticks,
        labels=None,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Set y-axis ticks and optional label properties for a subplot."""
        self._get_or_create_subplot(row, col).set_yticks(ticks, labels, **kwargs)

    def set_xticklabels(self, labels, row=None, col=None, **kwargs):
        """Set x-axis tick labels and text properties."""
        self._get_or_create_subplot(row, col).set_xticklabels(labels, **kwargs)

    def set_yticklabels(self, labels, row=None, col=None, **kwargs):
        """Set y-axis tick labels and text properties."""
        self._get_or_create_subplot(row, col).set_yticklabels(labels, **kwargs)

    def fill_between(
        self,
        x,
        y1,
        y2=0,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Fill the region between two curves on a subplot."""
        self._get_or_create_subplot(row, col).fill_between(
            x, y1, y2, layer=layer, **kwargs
        )

    def fill_betweenx(
        self,
        y,
        x1,
        x2=0,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Fill the area between two x-boundaries along y."""
        self._get_or_create_subplot(row, col).fill_betweenx(
            y, x1, x2, layer=layer, **kwargs
        )

    def errorbar(
        self,
        x,
        y,
        yerr=None,
        xerr=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add an error-bar line to a subplot."""
        self._get_or_create_subplot(row, col).errorbar(
            x, y, yerr=yerr, xerr=xerr, layer=layer, **kwargs
        )

    def axhline(
        self, y=0, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Add a full-width horizontal reference line to a subplot."""
        self._get_or_create_subplot(row, col).axhline(y=y, layer=layer, **kwargs)

    def axvline(
        self, x=0, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Add a full-height vertical reference line to a subplot."""
        self._get_or_create_subplot(row, col).axvline(x=x, layer=layer, **kwargs)

    def hlines(
        self,
        y,
        xmin,
        xmax,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add horizontal lines at specified y positions to a subplot."""
        self._get_or_create_subplot(row, col).hlines(
            y, xmin, xmax, layer=layer, **kwargs
        )

    def vlines(
        self,
        x,
        ymin,
        ymax,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add vertical lines at specified x positions to a subplot."""
        self._get_or_create_subplot(row, col).vlines(
            x, ymin, ymax, layer=layer, **kwargs
        )

    def axvspan(
        self,
        xmin,
        xmax,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a vertical shaded span across a subplot."""
        self._get_or_create_subplot(row, col).axvspan(xmin, xmax, layer=layer, **kwargs)

    def axhspan(
        self,
        ymin,
        ymax,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a horizontal shaded span across a subplot."""
        self._get_or_create_subplot(row, col).axhspan(ymin, ymax, layer=layer, **kwargs)

    def arrow(
        self,
        x,
        y,
        dx,
        dy,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add an arrow to a subplot."""
        self._get_or_create_subplot(row, col).arrow(x, y, dx, dy, layer=layer, **kwargs)

    def axline(
        self,
        xy1,
        xy2=None,
        slope=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add an infinitely extending line to a subplot."""
        self._get_or_create_subplot(row, col).axline(
            xy1, xy2=xy2, slope=slope, layer=layer, **kwargs
        )

    def annotate(
        self,
        text,
        xy,
        xytext=None,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add an annotation (with optional arrow) to a subplot."""
        self._get_or_create_subplot(row, col).annotate(
            text, xy, xytext=xytext, layer=layer, **kwargs
        )

    def text(
        self, x, y, s, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Add a text label at (x, y) on a subplot."""
        self._get_or_create_subplot(row, col).text(x, y, s, layer=layer, **kwargs)

    def imshow(
        self,
        data,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add an image/matrix plot to a subplot; ``imshow(da)`` takes a DataArray."""
        self._get_or_create_subplot(row, col).add_imshow(data, layer=layer, **kwargs)

    def add_image(
        self, data, layer=0, row: int | None = None, col: int | None = None, **kwargs
    ):
        """Matplotlib-style alias for ``imshow``."""
        self._get_or_create_subplot(row, col).add_image(data, layer=layer, **kwargs)

    def add_patch(
        self,
        patch,
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a Matplotlib patch to a subplot."""
        self._get_or_create_subplot(row, col).add_patch(patch, layer=layer, **kwargs)

    def colorbar(
        self,
        label: str = "",
        layer=0,
        row: int | None = None,
        col: int | None = None,
        **kwargs,
    ):
        """Add a colorbar to the most recent imshow() on a subplot (matplotlib backend)."""
        self._get_or_create_subplot(row, col).add_colorbar(
            label=label, layer=layer, **kwargs
        )

    def add_colorbar(self, label: str = "", layer=0, row=None, col=None, **kwargs):
        """Alias for ``colorbar``."""
        self.colorbar(label=label, layer=layer, row=row, col=col, **kwargs)

    # ------------------------------------------------------------------
    # Multi-subplot helpers
    # ------------------------------------------------------------------

    def subplot(self, row: int = 0, col: int = 0) -> LinePlot:
        """
        Return the LinePlot at position (row, col).

        Raises ValueError if no subplot has been created there yet.
        """
        sp = self._subplot_matrix[row][col]
        if sp is None:
            raise ValueError(
                f"No subplot at ({row}, {col}). "
                "Call add_subplot() or use Canvas.subplots() first."
            )
        return sp

    def twinx(self, row: int | None = None, col: int | None = None) -> LinePlot:
        """Create or return a secondary y-axis sharing a subplot's x-axis.

        The returned subplot accepts the same plotting methods as a regular
        subplot. With the Matplotlib backend it is rendered on ``ax.twinx()``.
        Only one secondary y-axis is supported per subplot.
        """
        self._get_or_create_subplot(row, col)
        if row is None:
            row, col = 0, 0
        key = (row, col)
        if key not in self._twinx_subplots:
            self._twinx_subplots[key] = LinePlot()
        return self._twinx_subplots[key]

    def twiny(self, row: int | None = None, col: int | None = None) -> LinePlot:
        """Create or return a secondary x-axis sharing a subplot's y-axis."""
        self._get_or_create_subplot(row, col)
        if row is None:
            row, col = 0, 0
        key = (row, col)
        if key not in self._twiny_subplots:
            self._twiny_subplots[key] = LinePlot()
        return self._twiny_subplots[key]

    @property
    def twinx_axes(self):
        """Return materialized Matplotlib secondary axes by ``(row, col)``."""
        return dict(self._matplotlib_twin_axes)

    @property
    def twiny_axes(self):
        """Return materialized Matplotlib secondary x-axes by ``(row, col)``."""
        return dict(self._matplotlib_twiny_axes)

    def iter_subplots(self):
        """Yield (row, col, subplot) for every initialized subplot, row-major."""
        for r in range(self.nrows):
            for c in range(self.ncols):
                sp = self._subplot_matrix[r][c]
                if sp is not None:
                    yield r, c, sp

    def suptitle(self, title: str, **kwargs):
        """
        Set a figure-level title (rendered above all subplots).

        Parameters:
        title (str): Title text.
        **kwargs: Forwarded to matplotlib's fig.suptitle (e.g., fontsize, y).
        """
        self._suptitle = title
        self._suptitle_kwargs = kwargs

    def supxlabel(self, label: str, **kwargs):
        """Set a figure-level x-axis label."""
        self._supxlabel = label
        self._supxlabel_kwargs = dict(kwargs)

    def supylabel(self, label: str, **kwargs):
        """Set a figure-level y-axis label."""
        self._supylabel = label
        self._supylabel_kwargs = dict(kwargs)

    def subplots_adjust(self, **kwargs):
        """Adjust subplot spacing after the figure is created."""
        self._subplots_adjust_kwargs = dict(kwargs)

    def tight_layout(self, **kwargs):
        """Apply Matplotlib's automatic tight layout after plotting."""
        self._tight_layout_kwargs = dict(kwargs)

    def set_tight_layout(self, tight=True, **kwargs):
        self._set_tight_layout = (tight, dict(kwargs))
        if tight:
            self._tight_layout_kwargs = dict(kwargs)

    def align_labels(self, **kwargs):
        self._align_labels = True

    def align_titles(self, **kwargs):
        self._align_titles = True

    def align_xlabels(self, **kwargs):
        self._align_xlabels = True

    def align_ylabels(self, **kwargs):
        self._align_ylabels = True

    def autofmt_xdate(self, **kwargs):
        self._autofmt_xdate_kwargs = dict(kwargs)

    def get_axes(self):
        """Return rendered Matplotlib axes, or the current subplot models."""
        if self._matplotlib_fig is not None:
            return self._matplotlib_fig.get_axes()
        return list(self._subplot_dict.values())

    def get_suptitle(self):
        return self._suptitle

    def get_supxlabel(self):
        return self._supxlabel

    def get_supylabel(self):
        return self._supylabel

    def set_size_inches(self, w, h=None, forward=True):
        """Set the figure size in inches, matching Matplotlib."""
        if h is None:
            try:
                w, h = w
            except (TypeError, ValueError) as exc:
                raise ValueError("set_size_inches expects (width, height)") from exc
        self._figsize = (float(w), float(h))
        self._width = None
        if forward and self._matplotlib_fig is not None:
            self._matplotlib_fig.set_size_inches(self._figsize, forward=True)

    def get_size_inches(self):
        """Return the figure size as ``(width, height)`` in inches."""
        if self._matplotlib_fig is not None:
            return self._matplotlib_fig.get_size_inches()
        if self._figsize is not None:
            return np.asarray(self._figsize, dtype=float)
        return np.asarray((6.4, 4.8), dtype=float)

    def set_figwidth(self, w):
        """Set the figure width in inches."""
        _, height = self.get_size_inches()
        self.set_size_inches(w, height)

    def set_figheight(self, h):
        """Set the figure height in inches."""
        width, _ = self.get_size_inches()
        self.set_size_inches(width, h)

    def get_figwidth(self):
        """Return the figure width in inches."""
        return float(self.get_size_inches()[0])

    def get_figheight(self):
        """Return the figure height in inches."""
        return float(self.get_size_inches()[1])

    def set_dpi(self, dpi):
        """Set the figure DPI used for rendering and export."""
        self._dpi = dpi
        if self._matplotlib_fig is not None:
            self._matplotlib_fig.set_dpi(dpi)

    def get_dpi(self):
        """Return the configured or rendered figure DPI."""
        if self._matplotlib_fig is not None:
            return self._matplotlib_fig.get_dpi()
        return self._dpi

    def add_tikzfigure(
        self,
        col=None,
        row=None,
        label=None,
        **kwargs,
    ):
        """
        Adds a subplot to the figure.

        Parameters:
        **kwargs: Arbitrary keyword arguments.
        """

        row, col = self.generate_new_rowcol(row, col)

        # Initialize the LinePlot for the given subplot position
        tikz_figure = TikzFigure(
            label=label,
            **kwargs,
        )
        self._subplot_matrix[row][col] = tikz_figure

        self._subplots[(row, col)] = tikz_figure
        return tikz_figure

    def add_subplot(
        self,
        col: int | None = None,
        row: int | None = None,
        figsize: tuple = (10, 6),
        title: str | None = None,
        caption: str | None = None,
        description: str | None = None,
        label: str | None = None,
        grid: bool = False,
        legend: bool = False,
        xmin: float | int | None = None,
        xmax: float | int | None = None,
        ymin: float | int | None = None,
        ymax: float | int | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        xscale: float | int = 1.0,
        yscale: float | int = 1.0,
        xshift: float | int = 0.0,
        yshift: float | int = 0.0,
    ):
        """
        Adds a subplot to the figure.

        Parameters:
        **kwargs: Arbitrary keyword arguments.
            - col (int): Column index for the subplot.
            - row (int): Row index for the subplot.
            - label (str): A name for the reader of the code; it changes nothing.
        """

        row, col = self.generate_new_rowcol(row, col)

        # Initialize the LinePlot for the given subplot position
        line_plot = LinePlot(
            title=title,
            grid=grid,
            legend=legend,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            xlabel=xlabel,
            ylabel=ylabel,
            xscale=xscale,
            yscale=yscale,
            xshift=xshift,
            yshift=yshift,
        )
        self._subplot_matrix[row][col] = line_plot

        self._subplots[(row, col)] = line_plot
        return line_plot

    def _render(
        self,
        backend: Backends = "matplotlib",
        savefig: bool = False,
        layers: list | None = None,
        usetex: bool | None = None,
        verbose: bool = False,
        matplotlib_postprocess=None,
        matplotlib_customizations=None,
        allow_unsupported: bool = False,
    ):
        """Render the canvas.

        ``matplotlib_customizations`` accepts either a callable receiving
        ``(figure, axes)`` or a mapping whose ``figure`` methods run once and
        whose ``axes`` methods run on every axes. Values are keyword arguments,
        or use ``{"args": [...], "kwargs": {...}}`` for positional and keyword
        arguments. A scalar value is passed as one positional argument.

        ``matplotlib_postprocess`` is an optional callable receiving
        ``(figure, axes)`` after a Matplotlib figure has been created. It can
        call any Matplotlib API, including APIs not wrapped by maxplotlib.
        Both options are only valid with the Matplotlib backend.
        """
        check_backend(backend)
        resolved_usetex = self._usetex if usetex is None else usetex

        if verbose:
            print(f"Plotting figure using backend: {backend}")

        if backend == "matplotlib":
            return self.plot_matplotlib(
                savefig=savefig,
                layers=layers,
                usetex=resolved_usetex,
                verbose=verbose,
                matplotlib_postprocess=matplotlib_postprocess,
                matplotlib_customizations=matplotlib_customizations,
            )
        elif (
            matplotlib_postprocess is not None or matplotlib_customizations is not None
        ):
            raise ValueError(
                "Matplotlib customizations are only supported with the matplotlib backend"
            )
        elif backend == "plotly":
            return self.plot_plotly(
                savefig=savefig,
                layers=layers,
                usetex=resolved_usetex,
                verbose=verbose,
                allow_unsupported=allow_unsupported,
            )
        elif backend == "plotext":
            return self.plot_plotext(
                savefig=savefig,
                layers=layers,
                verbose=verbose,
            )
        elif backend == "tikzfigure":
            return self.plot_tikzfigure(savefig=savefig, layers=layers, verbose=verbose)

    def _web_aspect(self) -> float | None:
        """Width over height of the canvas, when its size says so."""
        if self._figsize is not None:
            width, height = self._figsize
            return float(width) / float(height)
        if self._ratio == "golden":
            return 2 / (5**0.5 - 1)
        if isinstance(self._ratio, (int, float)) and self._ratio > 0:
            return 1 / float(self._ratio)
        return None

    def _save_plotly(
        self, fig, filename: str, include_plotlyjs: bool | str = True
    ) -> None:
        _, extension = os.path.splitext(filename)
        extension = extension.lower()
        if extension in {".html", ".htm"}:
            fig.write_html(filename, include_plotlyjs=include_plotlyjs)
            return
        if extension == ".json":
            # a web figure for the docs sites, see maxplotlib.web
            from maxplotlib.web import write_web_figure

            write_web_figure(fig, filename, aspect=self._web_aspect())
            return
        try:
            fig.write_image(filename)
        except Exception as exc:
            raise RuntimeError(
                "Plotly image export failed. For PNG/PDF/SVG export, install kaleido "
                "(e.g., `pip install -U kaleido`), or export to HTML instead."
            ) from exc

    def _matplotlib_style(self):
        """The canvas style of the last Matplotlib drawing, as an ``rc_context``."""
        return plt.rc_context(getattr(self, "_matplotlib_rc", None) or {})

    @contextmanager
    def _keep_matplotlib_figure(self):
        """Forget what is drawn with Matplotlib inside, and keep the figure before."""
        names = (
            "_plotted",
            "_matplotlib_fig",
            "_matplotlib_axes",
            "_matplotlib_twin_axes",
            "_matplotlib_twiny_axes",
            "_matplotlib_rc",
        )
        state = {name: getattr(self, name) for name in names if hasattr(self, name)}
        try:
            yield
        finally:
            for name in names:
                if name in state:
                    setattr(self, name, state[name])
                elif hasattr(self, name):
                    delattr(self, name)

    def _limits_drawn_with_matplotlib(self, layers) -> dict:
        """The limits of the x and y axis of every subplot and twin as Matplotlib draws them.

        The keys are ``(row, col, is_twin)``. The limits of a date axis are ``None``: they are
        numbers of days, which Plotly would not take for dates.
        """
        from matplotlib.dates import DateLocator

        def limits(ax):
            return {
                name: None if isinstance(locator, DateLocator) else ends
                for name, locator, ends in (
                    ("x", ax.xaxis.get_major_locator(), ax.get_xlim()),
                    ("y", ax.yaxis.get_major_locator(), ax.get_ylim()),
                )
            }

        before = set(plt.get_fignums())
        with self._keep_matplotlib_figure(), plt.rc_context(), plt.ioff():
            try:
                self.plot_matplotlib(layers=layers, usetex=False)
                axes = {
                    (*key, False): self._matplotlib_axes[key]
                    for key in self._subplot_dict
                }
                for key, twin in self._matplotlib_twin_axes.items():
                    axes[(*key, True)] = twin
                return {key: limits(ax) for key, ax in axes.items()}
            except Exception as error:
                raise ValueError(
                    "the plotly backend finds the limits of a subplot with a sloped axline "
                    "with Matplotlib, which cannot draw this canvas; set both limits of "
                    "both axes"
                ) from error
            finally:
                for number in set(plt.get_fignums()) - before:
                    plt.close(number)

    def _save(self, filename, layers, backend, include_plotlyjs) -> None:
        """Save one file, with all layers if ``layers`` is ``None``."""
        if backend != "matplotlib":
            fig = self._render(backend=backend, layers=layers)
            if backend == "plotly":
                self._save_plotly(fig, filename, include_plotlyjs=include_plotlyjs)
            else:
                fig.savefig(filename)
            return
        savefig_kwargs = {"dpi": self.dpi} if self.dpi is not None else {}
        if layers is None:
            if not self._plotted:
                self._render(backend="matplotlib", savefig=True)
            with self._matplotlib_style():
                self._matplotlib_fig.savefig(filename, **savefig_kwargs)
            return
        # the figure that was rendered before has other layers
        with self._keep_matplotlib_figure(), plt.ioff():
            fig, _ = self._render(backend="matplotlib", savefig=True, layers=layers)
            try:
                with self._matplotlib_style():
                    fig.savefig(filename, **savefig_kwargs)
            finally:
                plt.close(fig)

    def savefig(
        self,
        filename,
        backend: Backends = "matplotlib",
        layers: list | None = None,
        layer_by_layer: bool = False,
        verbose: bool = False,
        include_plotlyjs: bool | str = True,
    ):
        """Render and save the canvas.

        ``layers`` draws only these layers and adds them to the file name:
        ``savefig("a.png", layers=[0, 2])`` writes ``a_[0, 2].png``.
        ``layer_by_layer`` writes one file per layer, each with the layers up to
        it: ``a_[0].png``, ``a_[0, 1].png``, and so on, in the order of
        :attr:`layers`. A Matplotlib figure that was rendered before is saved as it
        is, with the changes made to it, unless layers are chosen.

        ``include_plotlyjs`` only applies to the Plotly backend when saving
        to an ``.html``/``.htm`` file (see ``fig.write_html`` in the Plotly
        docs). It defaults to ``True``, which bundles plotly.js into the
        file so it works offline. Pass ``"cdn"`` to instead reference
        plotly.js from a CDN, producing a much smaller file that requires
        network access to render.
        """
        check_backend(backend)
        if layer_by_layer:
            chosen = [x for x in self.layers if layers is None or x in layers]
            steps = [chosen[: end + 1] for end in range(len(chosen))]
        elif layers is not None:
            steps = [list(layers)]
        else:
            self._save(filename, None, backend, include_plotlyjs)
            if verbose:
                print(f"Saved {filename}")
            return
        stem, extension = os.path.splitext(filename)
        for step in steps:
            step_filename = f"{stem}_{step}{extension}"
            self._save(step_filename, step, backend, include_plotlyjs)
            if verbose:
                print(f"Saved {step_filename}")

    def plot(self, *args, backend=None, **kwargs):
        """Add a line, or render when called with backend options.

        ``canvas.plot(x, y, **style)`` is the convenient direct plotting form;
        ``canvas.plot(x, y, "o--")`` takes a Matplotlib format string and
        ``canvas.plot(y)`` plots against the index, as ``Axes.plot`` does.
        ``canvas.plot(da)`` plots a 1-D ``xarray.DataArray`` against its
        coordinate, labelling the axes from its attributes; ``hue=<dim>``
        draws a 2-D one as one line per value of ``dim``.
        Rendering is named explicitly by ``canvas.render(...)``; the legacy
        ``canvas.plot(backend=...)`` form remains supported.
        """
        explicit_render = backend is not None or (args and isinstance(args[0], str))
        if args and not isinstance(args[0], str):
            if len(args) > 3:
                raise TypeError("plot() takes x, y and a format string")
            layer = kwargs.pop("layer", 0)
            row = kwargs.pop("row", None)
            col = kwargs.pop("col", None)
            self._get_or_create_subplot(row, col).plot(*args, layer=layer, **kwargs)
            return self
        if args:
            if len(args) > 1:
                raise TypeError(
                    "plot() accepts at most one backend positional argument"
                )
            if backend is not None:
                raise TypeError("backend was provided both positionally and by keyword")
            backend = args[0]
        if backend is None:
            backend = "matplotlib"
        if explicit_render:
            warnings.warn(
                "canvas.plot(backend=...) is deprecated; use "
                "canvas.render(backend=...) instead",
                FutureWarning,
                stacklevel=2,
            )
        return self._render(backend=backend, **kwargs)

    def render(self, *args, **kwargs):
        """Render the canvas using the selected backend.

        This is the explicit name for the operation historically exposed as
        ``Canvas.plot(backend=...)``. The latter remains available for
        backwards compatibility.
        """
        return self._render(*args, **kwargs)

    # ------------------------------------------------------------------
    # Escape hatches: get the native object a backend builds, to edit with
    # that backend's own (more mature) API for anything maxplotlib doesn't
    # wrap. Each is a thin, discoverable alias for the corresponding
    # ``plot_<backend>()`` method; none of them display the result.
    # ------------------------------------------------------------------

    def get_matplotlib_figaxs(
        self,
        layers: list | None = None,
        usetex: bool | None = None,
        verbose: bool = False,
        matplotlib_postprocess=None,
        matplotlib_customizations=None,
    ):
        """Render with Matplotlib and return ``(figure, axes)`` to edit directly.

        Use this to reach any Matplotlib API maxplotlib doesn't wrap natively
        (custom artists, fine-grained styling, ``savefig`` options, ...).
        Further calls on the canvas after this one will not retroactively
        affect the returned objects; re-call to pick up later changes.
        """
        return self.plot_matplotlib(
            layers=layers,
            usetex=usetex,
            verbose=verbose,
            matplotlib_postprocess=matplotlib_postprocess,
            matplotlib_customizations=matplotlib_customizations,
        )

    def get_plotly_fig(
        self,
        layers: list | None = None,
        usetex: bool | None = None,
        verbose: bool = False,
        allow_unsupported: bool = False,
    ):
        """Render with Plotly and return the ``go.Figure`` to edit directly.

        Use this to reach any Plotly API maxplotlib doesn't wrap natively
        (``fig.update_traces()``, custom layout, ``fig.write_html()``, ...).
        """
        return self.plot_plotly(
            layers=layers,
            usetex=usetex,
            verbose=verbose,
            allow_unsupported=allow_unsupported,
        )

    def get_plotext_fig(self, layers: list | None = None, verbose: bool = False):
        """Render with plotext and return the ``PlotextFigure`` to edit directly."""
        return self.plot_plotext(layers=layers, verbose=verbose)

    def get_tikz_figure(self, verbose: bool = False):
        """Render with TikZ and return the ``TikzFigure`` to edit directly."""
        return self.plot_tikzfigure(verbose=verbose)

    def show(
        self,
        backend: Backends = "matplotlib",
        layers: list | None = None,
        usetex: bool | None = None,
        verbose: bool = False,
        block: bool = True,
        matplotlib_postprocess=None,
        matplotlib_customizations=None,
        allow_unsupported: bool = False,
    ):
        """
        Render and display the canvas.

        Parameters
        ----------
        block : bool, optional
            matplotlib backend only (default: True). Whether to block until
            the figure window is closed before returning. Passed straight to
            ``plt.show(block=...)`` rather than left at its default, because
            that default follows ``matplotlib.is_interactive()`` -- which
            other imported code (IPython, a prior interactive session) can
            flip to True behind this call's back, silently turning off
            blocking. Forcing it explicitly is what makes repeated
            ``canvas.show()`` calls in a loop display one figure at a time
            instead of every window appearing together.
        """
        check_backend(backend)
        if verbose:
            print(f"Showing canvas using backend: {backend}")
        if backend != "matplotlib" and (
            matplotlib_postprocess is not None or matplotlib_customizations is not None
        ):
            raise ValueError(
                "Matplotlib customizations are only supported with the matplotlib backend"
            )

        if backend == "matplotlib":
            if verbose:
                print("Generating Matplotlib figure for display...")
            fig, axes = self._render(
                backend="matplotlib",
                savefig=False,
                layers=layers,
                usetex=usetex,
                verbose=verbose,
                matplotlib_postprocess=matplotlib_postprocess,
                matplotlib_customizations=matplotlib_customizations,
            )
            if verbose:
                print("Displaying Matplotlib figure...")
            with self._matplotlib_style():
                if _display_matplotlib_figure_in_notebook(fig):
                    # IPython has rendered the figure already. Closing it prevents
                    # a later implicit pyplot display and releases its resources.
                    plt.close(fig)
                else:
                    plt.show(block=block)
            return fig, axes
        elif backend == "plotly":
            resolved_usetex = self._usetex if usetex is None else usetex
            fig = self.plot_plotly(
                savefig=False,
                layers=layers,
                usetex=resolved_usetex,
                verbose=verbose,
                allow_unsupported=allow_unsupported,
            )
            fig.show()
            # Plotly has already displayed the figure. Returning it from a
            # notebook cell would trigger a second implicit rich display.
            return None if _running_in_jupyter() else fig
        elif backend == "plotext":
            figure = self.plot_plotext(
                savefig=False,
                layers=layers,
                verbose=verbose,
            )
            figure.show()
            return figure
        elif backend == "tikzfigure":
            fig = self.plot_tikzfigure(savefig=False, verbose=verbose)
            # TikzFigure handles all rendering (single or multi-subplot)
            fig.show(transparent=False)
            # TikzFigure.__repr__ returns the generated TikZ source. Returning
            # it from a notebook cell would therefore print the source after
            # TikzFigure has already displayed the rendered image.
            return None if _running_in_jupyter() else fig

    def _plot_matplotlib(
        self,
        savefig: bool = False,
        layers: list | None = None,
        usetex: bool | None = None,
        verbose: bool = False,
        matplotlib_postprocess=None,
        matplotlib_customizations=None,
    ):
        if verbose:
            print("Generating Matplotlib figure...")

        resolved_usetex = self._usetex if usetex is None else usetex
        tex_fonts = setup_tex_fonts(fontsize=self.fontsize, usetex=resolved_usetex)
        render_dpi = self.dpi if savefig else None

        setup_plotstyle(
            tex_fonts=tex_fonts,
            axes_grid=True,
            axes_grid_which="major",
            grid_alpha=1.0,
            grid_linestyle="dotted",
        )
        if verbose:
            print("Plot style set up.")
            print(f"{self._figsize = } {self._width = } {self._ratio = }")
        subplot_kwargs = {
            "squeeze": False,
            "gridspec_kw": self._gridspec_kw,
            "sharex": self._sharex,
            "sharey": self._sharey,
        }
        if self._figsize is not None:
            subplot_kwargs["figsize"] = self._figsize
        elif self._width is not None:
            fig_width, fig_height = set_size(
                width=self._width,
                ratio=self._ratio,
                dpi=render_dpi,
                verbose=verbose,
            )
            subplot_kwargs["figsize"] = (fig_width, fig_height)
        if verbose:
            if "figsize" in subplot_kwargs:
                fig_width, fig_height = subplot_kwargs["figsize"]
                print(f"Figure size: {fig_width} x {fig_height} inches")
            else:
                print("Figure size: Matplotlib default")
            print(f"Render DPI override: {render_dpi} (export DPI: {self.dpi})")

        if render_dpi is not None:
            subplot_kwargs["dpi"] = render_dpi

        fig, axes = plt.subplots(
            self.nrows,
            self.ncols,
            **subplot_kwargs,
        )

        if verbose:
            print(f"Created Matplotlib figure and axes with shape {axes.shape}")

        if hasattr(self, "_import_layout"):
            for row in range(self.nrows):
                for col in range(self.ncols):
                    if (row, col) not in self._subplot_dict:
                        axes[row, col].remove()
                        axes[row, col] = None
            for slot, bounds in self._import_layout.items():
                axes[slot].set_position(bounds)
            if hasattr(self, "_import_layout_specs"):
                for slot, spec in self._import_layout_specs.clone(fig=fig).items():
                    if spec is not None:
                        axes[slot].set_subplotspec(spec)
                    else:
                        bounds = axes[slot].get_position(original=True).bounds
                        axes[slot].remove()
                        axes[slot] = fig.add_axes(bounds)
                if self._import_layout_engine is not None:
                    fig.set_layout_engine(copy.deepcopy(self._import_layout_engine))
            for slot, in_layout in self._import_in_layout.items():
                axes[slot].set_in_layout(in_layout)
            for direction, parent, child in self._import_shared_axes:
                getattr(axes[child], "share" + direction)(axes[parent])
            if hasattr(self, "_import_figure_style"):
                fig.set(**self._import_figure_style)
                fig.patch = self._import_figure_patch.clone(fig=fig)
                transform = fig.patch.get_transform()
                fig._set_artist_props(fig.patch)
                fig.patch.set_transform(transform)
        for (row, col), subplot in self._subplot_dict.items():
            ax = axes[row][col]
            if hasattr(subplot, "_import_projection"):
                position = ax.get_position().bounds
                ax.remove()
                ax = subplot._import_projection.clone(fig=fig)
                fig.add_axes(ax)
                ax.set_position(position)
                axes[row, col] = ax
            if isinstance(subplot, TikzFigure):
                plot_matplotlib(subplot, ax, layers=layers)
                ax.grid(False)
            else:
                subplot.plot_matplotlib(ax, layers=layers)

        if self._hide_empty_subplots:
            for row in range(self.nrows):
                for col in range(self.ncols):
                    if (row, col) not in self._subplot_dict:
                        axes[row][col].set_visible(False)
        figure_axes = [ax for ax in fig.axes if ax.get_visible()]
        for subplot in self._subplot_dict.values():
            figure_colorbar = getattr(subplot, "_figure_colorbar", None)
            if figure_colorbar is not None and figure_colorbar[0] is not None:
                mappable, label = figure_colorbar
                fig.colorbar(mappable, ax=figure_axes, label=label)

        if verbose:
            print("Finished plotting subplots.")

        if self._suptitle:
            suptitle_kwargs = dict(self._suptitle_kwargs)
            suptitle_kwargs.setdefault("fontsize", self.fontsize)
            fig.suptitle(self._suptitle, **suptitle_kwargs)

        if self._supxlabel:
            fig.supxlabel(self._supxlabel, **self._supxlabel_kwargs)
        if self._supylabel:
            fig.supylabel(self._supylabel, **self._supylabel_kwargs)
        if self._facet and self._suptitle and "top" not in self._subplots_adjust_kwargs:
            # About four font heights: the figure title plus subplot titles.
            room = 4 * self.fontsize / 72
            fig.subplots_adjust(top=max(0.5, 1 - room / fig.get_figheight()))
        if self._subplots_adjust_kwargs:
            fig.subplots_adjust(**self._subplots_adjust_kwargs)
        if self._tight_layout_kwargs is not None:
            fig.tight_layout(**self._tight_layout_kwargs)
        if self._align_labels:
            fig.align_labels()
        if self._align_titles:
            fig.align_titles()
        if self._align_xlabels:
            fig.align_xlabels()
        if self._align_ylabels:
            fig.align_ylabels()
        if self._autofmt_xdate_kwargs is not None:
            fig.autofmt_xdate(**self._autofmt_xdate_kwargs)

        if verbose:
            print("Set suptitle.")

        if self._caption:
            # read by the docs and gallery tools that write the figure on a page
            fig.caption = self._caption
        self._plotted = True
        self._matplotlib_fig = fig
        self._matplotlib_axes = axes
        self._matplotlib_twin_axes = {}
        for (row, col), twin_subplot in self._twinx_subplots.items():
            twin_axis = axes[row][col].twinx()
            twin_subplot.plot_matplotlib(twin_axis, layers=layers)
            self._matplotlib_twin_axes[(row, col)] = twin_axis
        self._matplotlib_twiny_axes = {}
        for (row, col), twin_subplot in self._twiny_subplots.items():
            twin_axis = axes[row][col].twiny()
            twin_subplot.plot_matplotlib(twin_axis, layers=layers)
            self._matplotlib_twiny_axes[(row, col)] = twin_axis
        if hasattr(self, "_import_layout"):
            from maxplotlib.backends.matplotlib.import_state import apply_axis_state

            for slot, direction, subplot in self._import_extra_twins:
                twin_axis = getattr(axes[slot], "twin" + direction)()
                subplot.plot_matplotlib(twin_axis, layers=layers)
            for specification in self._import_colorbars:
                if specification["standalone"] is not None:
                    from matplotlib.cm import ScalarMappable

                    mappable = ScalarMappable(
                        **copy.deepcopy(specification["standalone"])
                    )
                else:
                    artists = specification["target"]._import_rendered_artists.get(
                        specification["artist_id"], []
                    )
                    mappable = next(
                        (artist for artist in artists if hasattr(artist, "get_cmap")),
                        None,
                    )
                if mappable is None:
                    continue  # Its layer was excluded from this render.
                cax = fig.add_axes(specification["position"])
                colorbar = fig.colorbar(mappable, cax=cax, **specification["kwargs"])
                colorbar.set_label(
                    specification["label"], **specification["label_style"]
                )
                colorbar.set_ticks(specification["ticks"])
                colorbar.formatter = specification["formatter"].clone(cax)
                colorbar.update_ticks()
                apply_axis_state(cax, specification["state"])
                # a tick outside the bar, which the locators give, has widened it
                vertical = colorbar.orientation == "vertical"
                (cax.set_ylim if vertical else cax.set_xlim)(specification["limits"])
            for snapshot in self._import_figure_artists:
                artist = snapshot.clone(fig=fig)
                fig.add_artist(artist)
        if matplotlib_customizations is not None:
            _apply_matplotlib_customizations(fig, axes, matplotlib_customizations)
        if matplotlib_postprocess is not None:
            if not callable(matplotlib_postprocess):
                raise TypeError("matplotlib_postprocess must be callable")
            matplotlib_postprocess(fig, axes)
        return fig, axes

    def plot_matplotlib(
        self,
        savefig: bool = False,
        layers: list | None = None,
        usetex: bool | None = None,
        verbose: bool = False,
        matplotlib_postprocess=None,
        matplotlib_customizations=None,
    ):
        """
        Generate and optionally display the subplots.

        The canvas style (fonts, ticks, grid) applies while drawing only:
        Matplotlib's global ``rcParams`` are the same afterwards, so figures
        drawn later by other code keep their own style. ``savefig`` and
        ``show`` apply the style again while saving and showing.

        Parameters:
        filename (str, optional): Filename to save the figure.
        """
        before = dict(plt.rcParams)
        with plt.rc_context():
            result = self._plot_matplotlib(
                savefig=savefig,
                layers=layers,
                usetex=usetex,
                verbose=verbose,
                matplotlib_postprocess=matplotlib_postprocess,
                matplotlib_customizations=matplotlib_customizations,
            )
            # what the style changed, for saving and showing the figure later:
            # e.g. LaTeX text reads the font family when it is drawn
            self._matplotlib_rc = {
                key: value
                for key, value in plt.rcParams.items()
                if key in before and before[key] != value
            }
        return result

    def _validate_import_backend(self, backend, *, allow_unsupported=False):
        """Never silently drop native imported axes or figure decorations."""
        if not hasattr(self, "import_report") or allow_unsupported:
            return
        reasons = []
        if getattr(self, "_import_extra_twins", []):
            reasons.append("multiple twin axes")
        if getattr(self, "_import_figure_artists", []):
            reasons.append("native figure decorations")
        if getattr(self, "_import_colorbars", []):
            reasons.append("native colorbars")
        subplots = (
            list(self._subplot_dict.values())
            + list(self._twinx_subplots.values())
            + list(self._twiny_subplots.values())
        )
        for subplot in subplots:
            if hasattr(subplot, "_import_projection"):
                reasons.append("native projections")
            if getattr(subplot, "_import_child_axes", []):
                reasons.append("inset/secondary axes")
            for state in (
                getattr(subplot, "_import_axis_state", {}).get("axes", {}).values()
            ):
                scale = state["scale"].payload
                if scale.name not in ("linear", "log"):
                    reasons.append("native axis scales")
        if reasons:
            raise NotImplementedError(
                f"{backend} cannot render these imported features: {', '.join(sorted(set(reasons)))}. "
                "Use Matplotlib or import with fallback='raster'."
            )

    def plot_tikzfigure(
        self,
        savefig: bool = False,
        verbose: bool = False,
        *,
        layers: list | None = None,
        raster_dpi: float = 300,
        max_markers: int = 2000,
        max_items: int = 500,
        max_points: int = 20000,
        precision: int = 6,
    ) -> TikzFigure:
        """Render the canvas as a TikZ/pgfplots figure.

        The canvas is drawn with Matplotlib, off screen, and the drawn figure
        is converted with
        :func:`~maxplotlib.backends.tikzfigure.figure_to_tikz`: every subplot
        becomes a pgfplots axis at the same place and size, with its labels,
        ticks, legend and colorbar, lines, markers, bars, fills and text as
        pgfplots code, and meshes, images and other artists without a vector
        counterpart as images Matplotlib renders (``\\addplot graphics``).
        Every layout, twin axes and imported figure therefore converts.

        Parameters:
        savefig (bool): Unused; kept for the other backends' signature.
        verbose (bool): If True, print progress.
        layers (list): Draw only these layers, as with Matplotlib.
        raster_dpi (float): Resolution of the parts drawn as images.
        max_markers (int): Scatter plots with more points are drawn as an image.
        max_items (int): Collections with more differently styled items are
            drawn as an image.
        max_points (int): Lines with more points (after simplification) are
            drawn as an image.
        precision (int): Significant digits of the written coordinates.

        Returns:
        TikzFigure: Figure object that can be shown, saved (``.tikz`` and
        ``.tex`` with the images next to them, ``.pdf``, ``.png``) or
        compiled.
        """
        from maxplotlib.backends.tikzfigure import figure_to_tikz

        if verbose:
            print("Drawing the canvas with Matplotlib for the tikzfigure backend")
        # drawing with Matplotlib changes the global style and this canvas's
        # record of its Matplotlib figure; neither is meant to change here
        with self._keep_matplotlib_figure(), plt.rc_context(), plt.ioff():
            fig, _ = self.plot_matplotlib(savefig=False, layers=layers, verbose=verbose)
            try:
                tikz = figure_to_tikz(
                    fig,
                    raster_dpi=raster_dpi,
                    max_markers=max_markers,
                    max_items=max_items,
                    max_points=max_points,
                    precision=precision,
                )
            finally:
                plt.close(fig)
        if verbose:
            print(f"Converted {len(tikz.axes)} axes")
        return tikz

    def plot_plotext(
        self,
        savefig: bool = False,
        layers: list | None = None,
        verbose: bool = False,
    ) -> PlotextFigure:
        self._validate_import_backend("plotext")
        if self._twinx_subplots:
            raise NotImplementedError(
                "twinx plots are not supported by the plotext backend"
            )
        if verbose:
            print("Generating plotext figure...")

        figure = create_plotext_figure(self.nrows, self.ncols)

        for row, col, subplot in self.iter_subplots():
            ax = (
                figure
                if (self.nrows, self.ncols) == (1, 1)
                else figure.subplot(row + 1, col + 1)
            )
            if isinstance(subplot, TikzFigure):
                raise NotImplementedError(
                    "tikzfigure subplots cannot be rendered with the plotext backend."
                )
            subplot.plot_plotext(ax, layers=layers)

        wrapped = PlotextFigure(figure=figure, suptitle=self._suptitle)
        if savefig and isinstance(savefig, str):
            wrapped.savefig(savefig)

        self._plotext_figure = wrapped
        return wrapped

    def _plotly_subplots(self) -> dict:
        """Copies of the subplots and twins that agree on the axes they share.

        The keys are ``(row, col, is_twin)``, in the order Matplotlib draws them, the twins
        last. As there, the last scale and limits set for a shared axis count for all.
        """
        plots = {}
        for is_twin, subplots in enumerate((self._subplot_dict, self._twinx_subplots)):
            for (row, col), subplot in subplots.items():
                plots[row, col, bool(is_twin)] = copy.copy(subplot)
        shared = {}
        for (row, col, is_twin), plot in plots.items():
            plot._plotly_shared_limits = {}
            for axis, mode in (("x", self._sharex), ("y", self._sharey)):
                cells = {"all": (), "row": (row,), "col": (col,), "none": (row, col)}
                # The y axis of a twin is its own, also when the cells share theirs
                own = axis == "y" and is_twin
                group = (row, col, "twin") if own else cells[mode]
                shared.setdefault((axis, group), []).append(plot)
        for (axis, _), group in shared.items():
            scales = [plot._plotext_axis_scale(axis) for plot in group]
            scale = next((scale for scale in reversed(scales) if scale), None)
            limits, inverted = [None, None], False
            for plot in group:
                setattr(plot, f"_{axis}axis_scale", scale)
                limits, inverted = plot._own_plotly_limits(axis, limits, inverted)
            for plot in group:
                plot._plotly_shared_limits[axis] = limits, inverted
        return plots

    def plot_plotly(
        self,
        show=True,
        savefig=None,
        layers: list | None = None,
        usetex: bool | None = None,
        verbose: bool = False,
        allow_unsupported: bool = False,
    ):
        """
        Generate and optionally display the subplots using Plotly.

        Parameters:
        show (bool): Whether to display the plot.
        savefig (str, optional): Filename to save the figure if provided.
        verbose (bool): Whether to print verbose output.

        """

        self._validate_import_backend("plotly", allow_unsupported=allow_unsupported)
        if any(
            isinstance(subplot, TikzFigure) for _, _, subplot in self.iter_subplots()
        ):
            raise NotImplementedError(
                "tikzfigure subplots cannot be rendered with the plotly backend; "
                "use the matplotlib or tikzfigure backend"
            )
        resolved_usetex = self._usetex if usetex is None else usetex

        for subplot in self._subplot_dict.values():
            if (
                subplot._secondary_xaxis_settings is not None
                or subplot._secondary_yaxis_settings is not None
            ):
                raise NotImplementedError(
                    "secondary_xaxis and secondary_yaxis are currently supported "
                    "only by the matplotlib backend"
                )
        if self._twiny_subplots:
            raise NotImplementedError(
                "twiny is currently supported only by the matplotlib backend"
            )

        with plt.rc_context():  # Matplotlib's global style stays as it is
            setup_tex_fonts(
                fontsize=self.fontsize,
                usetex=resolved_usetex,
            )  # adjust or redefine for Plotly if needed

        # Create subplot titles in row-major order (Plotly expects rows*cols entries)
        subplot_titles = [""] * (self.nrows * self.ncols)
        for (row, col), sp in self._subplot_dict.items():
            index = row * self.ncols + col
            subplot_titles[index] = sp._title or ""

        specs = [
            [{"secondary_y": (r, c) in self._twinx_subplots} for c in range(self.ncols)]
            for r in range(self.nrows)
        ]
        # Matplotlib's names of the sharing, in Plotly's
        plotly_share = {"all": "all", "col": "columns", "row": "rows", "none": False}
        fig = make_subplots(
            rows=self.nrows,
            cols=self.ncols,
            subplot_titles=subplot_titles,
            specs=specs,
            shared_xaxes=plotly_share[self._sharex],
            shared_yaxes=plotly_share[self._sharey],
        )
        if self._hide_empty_subplots:
            for row in range(self.nrows):
                for col in range(self.ncols):
                    if (row, col) not in self._subplot_dict:
                        fig.update_xaxes(visible=False, row=row + 1, col=col + 1)
                        fig.update_yaxes(visible=False, row=row + 1, col=col + 1)

        # Plot each subplot and propagate axis labels/scale
        legend_names = set()
        barmode_hints = []
        axis_uses, twin_axis_uses = [], []  # see _set_plotly_ranges
        objects = []  # the arguments of _add_plotly_objects
        plots = self._plotly_subplots()
        for row, col in self._subplot_dict:
            line_plot = plots[row, col, False]
            twin_subplot = plots.get((row, col, True))
            traces, shapes, annotations = line_plot.plot_plotly(
                layers=layers,
                allow_unsupported=allow_unsupported,
                fontsize=self.fontsize,
            )
            if self._facet:
                # One legend entry per label across all subplots; clicking it
                # toggles the matching trace in every subplot.
                for trace in traces:
                    name = getattr(trace, "name", None)
                    if not name or trace.type in ("pie", "table"):
                        continue
                    trace.legendgroup = name
                    if name in legend_names:
                        trace.showlegend = False
                    legend_names.add(name)
            for trace in traces:
                if trace.type in ("pie", "table"):
                    fig.add_trace(trace)
                else:
                    fig.add_trace(trace, row=row + 1, col=col + 1)

            if line_plot._plotly_barmode_hint is not None:
                barmode_hints.append(line_plot._plotly_barmode_hint)

            # A second y axis in an earlier subplot shifts the numbers of the later ones
            axes = fig.get_subplot(row + 1, col + 1)
            _set_plotly_axis(axes.yaxis, line_plot, "y")

            if twin_subplot is not None:
                twin_traces, twin_shapes, twin_annotations = twin_subplot.plot_plotly(
                    layers=layers,
                    allow_unsupported=allow_unsupported,
                    fontsize=self.fontsize,
                )
                for trace in twin_traces:
                    if trace.type in ("pie", "table"):
                        fig.add_trace(trace)
                    else:
                        fig.add_trace(
                            trace,
                            row=row + 1,
                            col=col + 1,
                            secondary_y=True,
                        )
                twin_yaxis = fig.get_subplot(row + 1, col + 1, secondary_y=True).yaxis
                # Plotly puts the ticks at the heights of the first axis' ticks by default
                twin_yaxis.tickmode = "auto"
                _set_plotly_axis(twin_yaxis, twin_subplot, "y")
                if twin_subplot._is_axis_hidden():
                    twin_yaxis.visible = False
                objects.append(
                    (
                        twin_subplot,
                        twin_shapes,
                        twin_annotations,
                        axes.xaxis,
                        twin_yaxis,
                    )
                )

            _set_plotly_axis(axes.xaxis, line_plot, "x")
            drawn = [(line_plot, axes.yaxis)]
            if twin_subplot is not None:
                drawn.append((twin_subplot, twin_yaxis))
            has_axline = False
            for plot, yaxis in drawn:
                uses = twin_axis_uses if plot is twin_subplot else axis_uses
                key = None
                if plot._plotly_axlines:
                    key, has_axline = (row, col, plot is twin_subplot), True
                for name, plotly_axis in (("x", axes.xaxis), ("y", yaxis)):
                    image_inverted = plot._plotly_image_inverted[name]
                    uses.append((plotly_axis, plot, name, image_inverted, key))
            objects.append((line_plot, shapes, annotations, axes.xaxis, axes.yaxis))

            if line_plot._is_axis_hidden():
                axes.xaxis.visible = axes.yaxis.visible = False
            xref = axes.xaxis.plotly_name.replace("axis", "")
            equal = line_plot._axis_mode() in ("equal", "scaled", "image")
            if equal or line_plot._aspect == "equal":
                axes.yaxis.scaleanchor = xref
            elif isinstance(line_plot._aspect, (int, float)):
                axes.yaxis.update(scaleanchor=xref, scaleratio=float(line_plot._aspect))
            if has_axline and axes.yaxis.scaleanchor:
                # Plotly would widen a range beyond the ends of the line
                axes.xaxis.constrain = axes.yaxis.constrain = "domain"

        # The axis of an empty cell too: Plotly does not match axes of different types
        plotly_axes = [*fig.select_xaxes(), *fig.select_yaxes()]
        types = {_plotly_axis_group(ax): ax.type for ax in plotly_axes if ax.type}
        for plotly_axis in plotly_axes:
            plotly_axis.type = types.get(_plotly_axis_group(plotly_axis))
        _set_plotly_ranges(
            axis_uses + twin_axis_uses,
            functools.cache(lambda: self._limits_drawn_with_matplotlib(layers)),
        )
        for arguments in objects:  # an axline ends at the ranges
            _add_plotly_objects(fig, *arguments)

        # Update layout settings: tight margins, with room for the axis titles. A title needs a
        # standoff from its tick labels: with automargin (web figures) and no standoff, Plotly
        # pins it to the edge of the figure, half outside.
        subplots = self._subplot_dict.values()
        has_xlabel = any(getattr(sp, "_xlabel", None) for sp in subplots)
        has_ylabel = any(getattr(sp, "_ylabel", None) for sp in subplots)
        fig.update_layout(
            font=dict(size=self.fontsize),
            margin=dict(
                l=70 if has_ylabel else 10, r=10, t=40, b=60 if has_xlabel else 10
            ),
        )
        fig.update_xaxes(title_standoff=8)
        fig.update_yaxes(title_standoff=8)
        barmode = self._barmode
        if barmode is None:
            barmode = next(iter(barmode_hints), None)
        if barmode is not None:
            fig.update_layout(barmode=barmode)
        legend_kwargs = next(
            (
                subplot._legend_kwargs
                for subplot in self._subplot_dict.values()
                if subplot._legend and subplot._legend_kwargs
            ),
            None,
        )
        legend_layout = _plotly_legend_kwargs(legend_kwargs, self.fontsize)
        if legend_layout:
            fig.update_layout(legend=legend_layout)
        if self._suptitle:
            fig.update_layout(title=dict(text=self._suptitle, x=0.5))
        if self._caption:
            meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
            fig.update_layout(meta={**meta, "caption": self._caption})

        if savefig:
            try:
                fig.write_image(savefig)
            except Exception as exc:
                raise RuntimeError(
                    "Plotly image export failed. If you are exporting to PNG/PDF/SVG, "
                    "install kaleido (e.g., `pip install -U kaleido`)."
                ) from exc

        self._plotly_fig = fig
        return fig

    def to_json(
        self,
        layers: list | None = None,
        title: str | None = None,
        alt: str | None = None,
        white_plot: bool | None = None,
        verbose: bool = False,
        allow_unsupported: bool = False,
    ) -> str:
        """Render the canvas with the Plotly backend and return it as a web figure.

        A web figure is theme-neutral Plotly JSON without plotly.js, which the max-models
        docs theme embeds on a page with the site's colours (see :mod:`maxplotlib.web`).
        ``canvas.savefig("figure.plotly.json", backend="plotly")`` writes the same to a file.

        Parameters:
        layers (list, optional): The layers to draw.
        title (str, optional): The title and default caption. Default: the canvas caption,
            else the canvas title.
        alt (str, optional): A text alternative for the figure.
        white_plot (bool, optional): Keep a white plot area in dark mode.
        """
        import json

        from maxplotlib.web import web_figure

        fig = self.plot_plotly(
            show=False,
            layers=layers,
            verbose=verbose,
            allow_unsupported=allow_unsupported,
        )
        web = web_figure(
            fig, title=title, alt=alt, aspect=self._web_aspect(), white_plot=white_plot
        )
        return json.dumps(web, separators=(",", ":"))

    def to_html(
        self,
        layers: list | None = None,
        include_plotlyjs: bool | str = "cdn",
        full_html: bool = True,
        verbose: bool = False,
        allow_unsupported: bool = False,
    ) -> str:
        """Render the canvas with the Plotly backend and return standalone HTML.

        The returned markup embeds the figure data and calls plotly.js to
        render it in a browser. By default ``include_plotlyjs="cdn"``
        references plotly.js from a CDN instead of bundling it, producing a
        much smaller string suited to embedding in an existing page; pass
        ``include_plotlyjs=True`` to inline plotly.js for offline use, as
        ``savefig(..., backend="plotly")`` does. Set ``full_html=False`` to
        get just the ``<div>``/``<script>`` fragment for embedding inside a
        larger page (you must include plotly.js yourself in that case).
        """
        fig = self.plot_plotly(
            show=False,
            layers=layers,
            verbose=verbose,
            allow_unsupported=allow_unsupported,
        )
        return fig.to_html(include_plotlyjs=include_plotlyjs, full_html=full_html)

    # Property getters

    @property
    def dpi(self):
        return self._dpi

    @property
    def fontsize(self):
        return self._fontsize

    @property
    def nrows(self):
        return self._nrows

    @property
    def ncols(self):
        return self._ncols

    @property
    def caption(self):
        return self._caption

    @property
    def description(self):
        return self._description

    @property
    def label(self):
        return self._label

    @property
    def figsize(self):
        return self._figsize

    @property
    def usetex(self):
        return self._usetex

    @property
    def subplot_matrix(self):
        return self._subplot_matrix

    # Property setters

    @nrows.setter
    def nrows(self, value):
        self._nrows = value

    @ncols.setter
    def ncols(self, value):
        self._ncols = value

    @caption.setter
    def caption(self, value):
        self._caption = value

    @description.setter
    def description(self, value):
        self._description = value

    @label.setter
    def label(self, value):
        self._label = value

    @figsize.setter
    def figsize(self, value):
        self._figsize = value

    def __getitem__(self, key):
        """Allows accessing subplots by tuple index."""
        row, col = key
        if row >= self.nrows or col >= self.ncols:
            raise IndexError("Subplot index out of range")
        return self._subplot_matrix[row][col]

    def __setitem__(self, key, value):
        """Allows setting a subplot by tuple index."""
        row, col = key
        if row >= self.nrows or col >= self.ncols:
            raise IndexError("Subplot index out of range")
        self._subplot_matrix[row][col] = value

    def __repr__(self):
        return f"Canvas(nrows={self.nrows}, ncols={self.ncols}, caption={self.caption}, label={self.label})"

    # Magic methods
    def __str__(self):
        return f"Canvas(nrows={self.nrows}, ncols={self.ncols}, figsize={self.figsize})"


if __name__ == "__main__":
    c = Canvas(ncols=2, nrows=2)
    sp = c.add_subplot()
    sp.plot([0, 1, 2, 3], [0, 1, 4, 9], label="Line 1")
    c.render(backend="matplotlib")
    print("done")
