import copy
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.cbook import boxplot_stats
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D

from maxplotlib.subfigure.areas import joined, polygons, regions_between
from maxplotlib.subfigure.bars import bar_centers, bar_thickness
from maxplotlib.subfigure.error_bars import LIMITS, draws_bars_only, error_bars
from maxplotlib.subfigure.histogram import Histogram, hist_data
from maxplotlib.subfigure.moved_data import (
    Move,
    box_positions,
    box_widths,
    image_extent,
    is_horizontal,
    split_datasets,
)
from maxplotlib.subfigure.plotly_styles import (
    area_style,
    arrow_style,
    bar_style,
    dataset_style,
    error_style,
    font_style,
    is_one_color,
    is_one_linestyle,
    line_marker,
    line_mode,
    line_style,
    marker_size,
    one_bar_style,
    per_item,
    plotly_color,
    plotly_dash,
    plotly_symbol,
    points_style,
    stairs_outline,
    stem_styles,
)
from maxplotlib.subfigure.units import Units
from maxplotlib.utils import xarray_support
from maxplotlib.utils.plot_format import (
    apply_plot_format,
    canonical_line_kwargs,
    draws_no_line,
)

# Keyword arguments that every drawing method accepts and that are handled by
# maxplotlib itself rather than being forwarded to a backend drawing call.
_NEUTRAL_KWARGS = ("hover", "meta")
_FACE_COLORS = ("color", "facecolor", "facecolors")


def _mpl_mappable_kwargs(line):
    """Kwargs for a Matplotlib color-mapped artist.

    ``colorbar`` is a Plotly-only flag; Matplotlib adds colorbars through a
    separate ``colorbar()`` entry, and would reject it as an artist property.
    """
    return {k: v for k, v in line["kwargs"].items() if k != "colorbar"}


def _sample_colormap(colormap, count, *, css=True):
    """Sample ``count`` colors from a colormap, for either backend.

    ``colormap`` may be a Matplotlib colormap name (``"viridis"``), a Plotly
    colorscale name (``"Viridis"``), a Matplotlib ``Colormap`` instance, or an
    explicit sequence of colors.  Returns CSS color strings when ``css`` is
    true (Plotly) and Matplotlib RGBA tuples otherwise, so one ``colormap=``
    argument serves every backend.
    """
    count = max(int(count), 1)
    if isinstance(colormap, (list, tuple)):
        colors = list(colormap)
        if not colors:
            colors = ["#1f77b4"]
        sampled = [colors[index % len(colors)] for index in range(count)]
        if css:
            import matplotlib.colors as mcolors

            return [
                (
                    color
                    if isinstance(color, str)
                    else mcolors.to_hex(color, keep_alpha=True)
                )
                for color in sampled
            ]
        return sampled

    positions = np.linspace(0, 1, count) if count > 1 else np.array([0.5])
    try:
        import matplotlib.colors as mcolors

        cmap = plt.get_cmap(colormap)
        rgba = [cmap(float(position)) for position in positions]
        if css:
            return [mcolors.to_hex(color, keep_alpha=False) for color in rgba]
        return rgba
    except (ValueError, TypeError):
        pass

    from plotly.colors import sample_colorscale
    from plotly.exceptions import PlotlyError

    try:
        css_colors = sample_colorscale(colormap, list(positions))
    except PlotlyError as error:
        raise ValueError(f"unknown colormap {colormap!r}") from error
    if css:
        return list(css_colors)

    import matplotlib.colors as mcolors

    converted = []
    for color in css_colors:
        numbers = [float(value) for value in re.findall(r"[\d.]+", str(color))]
        if len(numbers) >= 3:
            converted.append(tuple(value / 255.0 for value in numbers[:3]) + (1.0,))
        else:
            converted.append(mcolors.to_rgba(color))
    return converted


def _flame_frame_colors(kwargs, depths, count, *, css):
    """Resolve one color per flame-chart frame.

    ``colors=`` (one entry per frame, or a single color) wins; otherwise the
    frames are colored by stack depth from ``colormap=``.
    """
    explicit = kwargs.get("colors", kwargs.get("color"))
    if explicit is not None:
        if isinstance(explicit, str) or not hasattr(explicit, "__len__"):
            return [explicit] * count
        explicit = list(explicit)
        if explicit:
            return [explicit[index % len(explicit)] for index in range(count)]

    default = "Viridis" if css else "viridis"
    colormap = kwargs.get("colormap", default)
    max_depth = int(depths.max()) + 1 if count else 1
    palette = _sample_colormap(colormap, max_depth, css=css)
    return [palette[int(depth) % len(palette)] for depth in depths]


#: Matplotlib's ``where`` of a step plot as Plotly's line shape.
_PLOTLY_STEP_SHAPES = {"pre": "vh", "post": "hv", "mid": "hvh"}


def _wide_frames(starts, durations):
    """Which frames of a flame chart have room for a label: a tenth of its width."""
    if not len(durations):
        return []
    ends = np.concatenate([starts, starts + durations])
    return np.abs(durations) > 0.1 * np.ptp(ends)


def _plotly_arrow(arrowprops, fontsize):
    """The heads, color and width of an ``annotate`` arrow, as Plotly names them.

    Matplotlib's own arrow reads the names and the arrow style. The color is left in
    Matplotlib's words, as Plotly also takes CSS colors. Plotly has one color for an arrow:
    that of the line, or of the inside for the styles that are an area ("simple" and "fancy").
    Its arrows are straight and solid: ``connectionstyle`` and ``linestyle`` have no effect.
    """
    from matplotlib.colors import to_rgba
    from matplotlib.patches import ArrowStyle, FancyArrowPatch

    props = dict(arrowprops)
    named = "arrowstyle" in props
    old = (
        {key: props.pop(key, None) for key in ("width", "headwidth")}
        if not named
        else {}
    )
    for key in ("relpos",) if named else ("headlength", "shrink"):
        props.pop(key, None)
    color = props.pop("color", None)
    # In Matplotlib, color wins over the long names, but the short ones win over it
    edge, face = (
        [props.pop(short, None), color, props.pop(long, None)]
        for short, long in (("ec", "edgecolor"), ("fc", "facecolor"))
    )
    patch = FancyArrowPatch((0, 0), (1, 1), **props)
    style, linewidth = patch.get_arrowstyle(), patch.get_linewidth()
    points = props.get("mutation_scale")
    if points is None:
        points = fontsize

    if isinstance(style, (ArrowStyle.Simple, ArrowStyle.Fancy)):
        heads = "end"
        width, head_width = style.tail_width * points, style.head_width * points
        if not named:
            width = 4 if old["width"] is None else old["width"]
            head_width = 12 if old["headwidth"] is None else old["headwidth"]
        choices = [*face, patch.get_facecolor()]
    else:
        name = getattr(style, "arrow", "")
        if not name or set(name.replace("<|", "").replace("|>", "")) & set("[]|"):
            raise NotImplementedError(
                f"Plotly has no arrow style {arrowprops['arrowstyle']!r}; use the matplotlib "
                "backend, or a style with plain heads such as '->'"
            )
        heads = "+".join(
            end for end, sign in (("end", ">"), ("start", "<")) if sign in name
        )
        # Two sides drawn with the line
        width, head_width = linewidth, 2 * style.head_width * points + linewidth
        choices = [*edge, patch.get_edgecolor()]
    color = next(choice for choice in choices if choice is not None)
    if width <= 0 or (isinstance(color, str) and color.lower() == "none"):
        color = (0, 0, 0, 0)
    elif patch.get_alpha() is not None and is_color_like(color):
        color = to_rgba(color, patch.get_alpha())
    width = max(float(width), 0.1)  # the smallest Plotly takes
    size = max(float(head_width) / (5 * width), 0.3)  # its heads are 5 line widths wide
    return dict(
        arrowside=heads or "none",
        arrowhead=2,
        startarrowhead=2,
        arrowsize=size,
        startarrowsize=size,
        arrowwidth=width,
        arrowcolor=color,
    )


def _colormap_to_plotly_colorscale(colormap, steps=17):
    """Convert a Matplotlib colormap name into a Plotly colorscale.

    Plotly only recognizes its own colorscale names (``"Viridis"``, not
    ``"viridis"``, and nothing at all for names like ``"coolwarm"``), so a
    Matplotlib ``cmap=`` on a value-colored scatter has to be resampled into
    an explicit ``[[fraction, color], ...]`` list to render at all.
    """
    positions = np.linspace(0, 1, steps)
    colors = _sample_colormap(colormap, steps, css=True)
    return [[float(position), color] for position, color in zip(positions, colors)]


def _is_upright_rectangle(patch):
    from matplotlib.patches import Rectangle

    return isinstance(patch, Rectangle) and patch.get_angle() % 360 == 0


def _patch_outline(patch):
    """The corners of a closed Matplotlib patch in data coordinates, one row each.

    A circle or an ellipse gets enough corners to look round. ``None`` for a patch
    whose outline is not one closed polygon.
    """
    from matplotlib.patches import Arc, Ellipse, Polygon, Rectangle

    if isinstance(patch, Rectangle):
        corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        return patch.get_patch_transform().transform(corners)
    if isinstance(patch, Ellipse) and not isinstance(patch, Arc):  # and Circle
        angles = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        circle = np.column_stack([np.cos(angles), np.sin(angles)])
        return patch.get_patch_transform().transform(circle)
    if isinstance(patch, Polygon):
        return np.asarray(patch.get_xy(), dtype=float)
    return None


def _named_transform(ax, name: str):
    """The Matplotlib transform of a named coordinate system of ``ax``."""
    transforms = {
        "data": ax.transData,
        "axes": ax.transAxes,
        "figure": ax.figure.transFigure,
    }
    if name not in transforms:
        raise ValueError(
            f"transform must be one of {sorted(transforms)} or a Matplotlib "
            f"transform, got {name!r}"
        )
    return transforms[name]


class Node:
    def __init__(self, x, y, label="", content="", layer=0, **kwargs):
        self.x = x
        self.y = y
        self.label = label
        self.content = content
        self.layer = layer
        self.options = kwargs


class Path:
    def __init__(
        self,
        nodes,
        path_actions=[],
        cycle=False,
        label="",
        layer=0,
        **kwargs,
    ):
        self.nodes = nodes
        self.path_actions = path_actions
        self.cycle = cycle
        self.layer = layer
        self.label = label
        self.options = kwargs


class LinePlot:
    """A subplot's drawing surface.

    Every drawing method accepts two backend-neutral keyword arguments in
    addition to the ones it forwards to the backend:

    ``hover``
        Hover text for the artists this call creates. A single string, one
        entry per point, or a 2-D array for image-like plots. Rendered by the
        Plotly backend (as ``hovertext``, with an invisible overlay trace for
        shapes, which cannot show hover text themselves) and ignored by the
        other backends.
    ``meta``
        An opaque tag attached to everything this call creates: ``meta`` on
        Plotly traces, ``gid`` on Matplotlib artists. Use it to find the
        artists again by identity instead of by drawing order.

    Neither is forwarded to the backend drawing call, so ``hover=`` never
    reaches ``ax.bar()``.
    """

    def __init__(
        self,
        title: str | None = None,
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
        Initialize the LinePlot class for a subplot.

        Parameters:
            title (str): Title of the plot.
            caption (str): Caption for the plot.
            description (str): Description of the plot.
            label (str): Label for the plot.
            grid (bool): Whether to display grid lines (default is False).
            legend (bool): Whether to display legend (default is False).
            xmin, xmax, ymin, ymax (float): Axis limits.
            xlabel, ylabel (str): Axis labels.
            xshift, yshift (float): Added to all data of the subplot.
            xscale, yscale (float): Factors for the shifted data.

        A value ``x`` is drawn at ``(x + xshift) * xscale`` by every backend. That holds
        for all numbers in data units, also limits and ticks; the numbers on the axes are
        the drawn values. Bars stand at 0, so ``height`` and ``bottom`` are scaled only.
        ``pie``, ``table``, the rows of ``gantt`` and ``flame_chart`` and the counts of
        ``hist`` stay as they are.
        """

        self._title = title
        self._caption = None
        self._grid = grid
        self._legend = legend
        self._legend_kwargs: dict = {}
        self._xmin = xmin
        self._xmax = xmax
        self._ymin = ymin
        self._ymax = ymax
        self._xlabel = xlabel
        self._ylabel = ylabel
        self._xlabel_kwargs: dict = {}
        self._ylabel_kwargs: dict = {}
        self._title_kwargs: dict = {}
        self._tick_params: dict = {}
        self._xscale = xscale
        self._yscale = yscale
        self._xshift = xshift
        self._yshift = yshift

        # Axis scale type ('linear', 'log', 'symlog')
        self._xaxis_scale: str | None = None
        self._yaxis_scale: str | None = None
        self._xaxis_scale_kwargs: dict = {}
        self._yaxis_scale_kwargs: dict = {}
        self._axis_off = False
        self._axisbelow = None
        self._facecolor = None
        self._margins: dict = {}
        self._invert_xaxis = False
        self._invert_yaxis = False
        self._minorticks = None
        self._locator_params: dict = {}
        self._ticklabel_format: dict = {}
        self._bar_label_kwargs: dict | None = None
        self._clabel_kwargs: dict | None = None
        self._rasterization_zorder = None
        self._axis_settings: dict = {}
        # The limits of each axis with those of the subplots that share it, set by the canvas
        self._plotly_shared_limits: dict = {}
        self._autoscale_settings: dict | None = None
        self._autoscale_view_settings: dict | None = None
        self._relim_settings: dict | None = None
        self._box_aspect = None
        self._secondary_xaxis_settings: dict | None = None
        self._secondary_yaxis_settings: dict | None = None
        self._frame_on = None
        self._visible = None
        self._alpha = None
        self._zorder = None
        self._rasterized = None
        self._autoscale_on = None
        self._autoscalex_on = None
        self._autoscaley_on = None
        self._xmargin = None
        self._ymargin = None
        self._adjustable = None
        self._anchor = None

        # Custom tick positions and labels
        self._xticks: list | None = None
        self._xticklabels: list | None = None
        self._xtick_kwargs: dict = {}
        self._xticklabel_kwargs: dict = {}
        self._yticks: list | None = None
        self._yticklabels: list | None = None
        self._ytick_kwargs: dict = {}
        self._yticklabel_kwargs: dict = {}

        # Aspect ratio
        self._aspect = None

        # List to store line data, each entry contains x and y data, label, and plot kwargs
        self.line_data = []
        self.layered_line_data = {}

        # Initialize lists to hold Node and Path objects
        self.nodes = []
        self.paths = []

        # Counter for unnamed nodes
        self._node_counter = 0

    def add_caption(self, caption):
        self._caption = caption

    def _add(self, obj, layer):
        # ``hover`` and ``meta`` are backend-neutral: they are meaningful to
        # Plotly (hover text / addressable traces) and meaningless to the
        # other backends, which forward **kwargs straight to their drawing
        # calls.  Lift them out of ``kwargs`` here, once, so that every
        # drawing method accepts them without leaking them into Matplotlib.
        kwargs = obj.get("kwargs")
        if isinstance(kwargs, dict):
            # The ``c`` of a scatter plot can be data, and goes together with ``color``
            keep = ("c",) if obj["plot_type"] == "scatter" else ()
            kwargs = obj["kwargs"] = canonical_line_kwargs(kwargs, keep)
            for key in _NEUTRAL_KWARGS:
                if key in kwargs:
                    obj[key] = kwargs.pop(key)
        for key in _NEUTRAL_KWARGS:
            obj.setdefault(key, None)
        self.line_data.append(obj)
        if layer in self.layered_line_data:
            self.layered_line_data[layer].append(obj)
        else:
            self.layered_line_data[layer] = [obj]

    def add_line(
        self,
        x,
        y,
        fmt=None,
        layer=0,
        **kwargs,
    ):
        """
        Add a line to the subplot.

        Parameters:
        x (array-like): X-axis data.
        y (array-like): Y-axis data.
        fmt (str): Matplotlib format string, e.g. ``"o"``, ``"x--"`` or
            ``"k:"`` (see :func:`~maxplotlib.utils.plot_format.parse_plot_format`).
            A marker without a line style draws the markers only. A keyword
            argument wins over the same setting in ``fmt``.
        layer (int): Layer index (default 0).
        **kwargs: Additional keyword arguments forwarded to the backend
            (e.g., color, linestyle, label, linewidth). Matplotlib's short
            names (``ls``, ``lw``, ``ms``, ``c``, ``mec``, ``mew``, ``mfc``)
            are accepted by every backend.
        """
        if fmt is not None and not isinstance(fmt, str):
            raise TypeError(
                "the third positional argument of a line is a format string; "
                "pass the layer as layer=..."
            )
        ld = {
            "x": np.array(x),
            "y": np.array(y),
            "layer": layer,
            "plot_type": "plot",
            "kwargs": apply_plot_format(fmt, kwargs),
        }
        self._add(ld, layer)

    def _set_default_labels(self, xlabel, ylabel, da=None):
        """Set axis labels, and a title from ``da``, that the user has not set."""
        if not self._xlabel and xlabel:
            self._xlabel = xlabel
        if not self._ylabel and ylabel:
            self._ylabel = ylabel
        if da is not None and not self._title:
            self._title = xarray_support.title(da) or self._title

    def _plot_dataarray(self, method, da, layer, kwargs):
        """Draw a DataArray as lines or points with ``method(x, y, ...)``.

        Axes are labelled from the array's attributes and the title from its
        single-value coordinates, unless already set. ``xcoord=`` names the
        dimension or 1-D coordinate to plot against; ``ycoord=`` does the same
        with the coordinate on the y-axis, e.g. for vertical profiles.
        ``hue=<dim>`` draws a 2-D array as one labelled series per value of
        ``dim``, colored ``C0``, ``C1``, ... unless ``color`` is given, and
        shows the legend unless ``add_legend=False``.
        """
        hue = kwargs.pop("hue", None)
        add_legend = kwargs.pop("add_legend", True)
        if hue is not None and "label" in kwargs:
            raise TypeError("label= cannot be combined with hue=")
        data = xarray_support.line_data(
            da, hue=hue, x=kwargs.pop("xcoord", None), y=kwargs.pop("ycoord", None)
        )
        if data.vertical:
            self._set_default_labels(data.value_label, data.coord_label, da)
        else:
            self._set_default_labels(data.coord_label, data.value_label, da)
        cycle_colors = hue is not None and not {"color", "c"} & kwargs.keys()
        for i, (positions, values, label) in enumerate(data.lines):
            line_kwargs = dict(kwargs)
            if label is not None:
                line_kwargs["label"] = label
            if cycle_colors:
                line_kwargs["color"] = f"C{i % 10}"
            if data.vertical:
                method(values, positions, layer=layer, **line_kwargs)
            else:
                method(positions, values, layer=layer, **line_kwargs)
        if hue is not None and add_legend:
            self._legend = True

    def plot(self, x, y=None, fmt=None, layer=0, **kwargs):
        """Draw a line, as Matplotlib's ``Axes.plot``.

        ``plot(x, y)``, ``plot(x, y, "o--")`` and ``plot(y)`` or
        ``plot(y, "o")`` (against the index) are accepted; the format string
        and the keyword arguments are those of :meth:`add_line`.

        ``plot(da)`` with a 1-D ``xarray.DataArray`` plots it against its
        coordinate; see :meth:`_plot_dataarray`.
        """
        if isinstance(y, str):  # plot(y, fmt)
            if fmt is not None:
                raise TypeError("plot() got two format strings")
            y, fmt = None, y
        if y is None:
            if xarray_support.is_dataarray(x):
                if fmt is not None:
                    kwargs = apply_plot_format(fmt, kwargs)
                self._plot_dataarray(self.add_line, x, layer, kwargs)
                return
            x, y = np.arange(len(x)), x
        self.add_line(x, y, fmt, layer=layer, **kwargs)

    @staticmethod
    def _mesh_of(da, kwargs, method):
        return xarray_support.mesh_data(
            da,
            x=kwargs.pop("xcoord", None),
            y=kwargs.pop("ycoord", None),
            method=method,
        )

    def _mesh_dataarray(self, method, da, layer, kwargs, add_colorbar=True, name=None):
        """Draw a 2-D DataArray with ``method(x, y, z, ...)``.

        ``xcoord=``/``ycoord=`` name the dimension or coordinate for each
        axis; 2-D coordinates give a curvilinear mesh. Colors follow xarray's
        defaults (see :func:`xarray_support.color_limits`, including
        ``robust=`` and ``center=``). A colorbar labelled from the array is
        added unless ``add_colorbar=False``.
        """
        add_colorbar = kwargs.pop("add_colorbar", add_colorbar)
        mesh = self._mesh_of(da, kwargs, name or method.__name__)
        self._set_default_labels(mesh.xlabel, mesh.ylabel, da)
        xarray_support.color_limits(mesh.z, kwargs)
        method(mesh.x, mesh.y, mesh.z, layer=layer, **kwargs)
        if add_colorbar:
            self.add_colorbar(label=mesh.zlabel, layer=layer)

    def scatter(self, x, y=None, layer=0, **kwargs):
        """
        Add a scatter plot to the subplot.

        ``scatter(da)`` accepts an ``xarray.DataArray`` like :meth:`plot`.

        Parameters:
        x (array-like): X-axis data.
        y (array-like): Y-axis data.
        layer (int): Layer index (default 0).
        **kwargs: Additional keyword arguments forwarded to the backend
            (e.g., color, marker, s, label).
        """
        if y is None:
            if not xarray_support.is_dataarray(x):
                raise TypeError("scatter(x, y) requires both x and y data")
            self._plot_dataarray(self.scatter, x, layer, kwargs)
            return
        ld = {
            "x": np.array(x),
            "y": np.array(y),
            "layer": layer,
            "plot_type": "scatter",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def bar(self, x, height, layer=0, **kwargs):
        """
        Add a bar chart to the subplot.

        Parameters:
        x (array-like): X positions of the bars.
        height (array-like): Heights of the bars.
        layer (int): Layer index (default 0).
        **kwargs: Additional keyword arguments forwarded to the backend
            (e.g., color, width, bottom, alpha, edgecolor, linewidth, label).
            ``bottom`` stacks the bars on every backend (it becomes Plotly's
            ``base``), and ``log=True`` sets the scale of the axis with the heights.
        """
        if kwargs.pop("log", False):
            self.set_yscale("log")
        ld = {
            "x": np.array(x),
            "height": np.array(height),
            "layer": layer,
            "plot_type": "bar",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def barh(self, y, width, layer=0, **kwargs):
        """Add a horizontal bar chart.

        ``left`` offsets the bars on every backend (it becomes Plotly's
        ``base``); ``height``, ``alpha`` and ``edgecolor`` are honored too, and
        ``log=True`` sets the scale of the axis with the widths.
        """
        if kwargs.pop("log", False):
            self.set_xscale("log")
        self._add(
            {
                "y": np.array(y),
                "width": np.array(width),
                "layer": layer,
                "plot_type": "barh",
                "kwargs": kwargs,
            },
            layer,
        )

    def hist(self, x, bins=10, layer=0, **kwargs):
        """Add a histogram; ``log=True`` sets the scale of the axis with the counts."""
        if kwargs.pop("log", False):
            if is_horizontal(kwargs):
                self.set_xscale("log")
            else:
                self.set_yscale("log")
        self._add(
            {
                "x": hist_data(x),
                "bins": bins,
                "layer": layer,
                "plot_type": "hist",
                "kwargs": kwargs,
            },
            layer,
        )

    def step(self, x, y, layer=0, **kwargs):
        """Add a step plot."""
        self._add(
            {
                "x": np.array(x),
                "y": np.array(y),
                "layer": layer,
                "plot_type": "step",
                "kwargs": kwargs,
            },
            layer,
        )

    def stairs(self, values, edges=None, baseline=0, layer=0, **kwargs):
        """Add a stairs plot."""
        self._add(
            {
                "values": np.array(values),
                "edges": edges,
                "baseline": baseline,
                "layer": layer,
                "plot_type": "stairs",
                "kwargs": kwargs,
            },
            layer,
        )

    def broken_barh(self, xranges, yrange, layer=0, **kwargs):
        """Add horizontal bars with gaps between x ranges."""
        self._add(
            {
                "xranges": list(xranges),
                "yrange": yrange,
                "layer": layer,
                "plot_type": "broken_barh",
                "kwargs": kwargs,
            },
            layer,
        )

    def pie(self, x, layer=0, **kwargs):
        """Add a pie chart."""
        self._add(
            {"x": np.array(x), "layer": layer, "plot_type": "pie", "kwargs": kwargs},
            layer,
        )

    def bar_label(self, **kwargs):
        """Label the bars with their values.

        ``kwargs`` are Matplotlib's; the Plotly backend uses ``fmt`` and ``padding``.
        """
        self._bar_label_kwargs = dict(kwargs)

    def clabel(self, **kwargs):
        """Label contour lines and filled contour levels."""
        self._clabel_kwargs = dict(kwargs)

    def set_rasterization_zorder(self, z):
        """Rasterize artists below the given z-order when exporting."""
        self._rasterization_zorder = z

    def stem(self, x, y, layer=0, **kwargs):
        """Add a stem plot."""
        self._add(
            {
                "x": np.array(x),
                "y": np.array(y),
                "layer": layer,
                "plot_type": "stem",
                "kwargs": kwargs,
            },
            layer,
        )

    def stackplot(self, x, *ys, layer=0, **kwargs):
        """Add a stacked area plot."""
        self._add(
            {
                "x": np.array(x),
                "ys": [np.array(y) for y in ys],
                "layer": layer,
                "plot_type": "stackplot",
                "kwargs": kwargs,
            },
            layer,
        )

    def boxplot(self, x, layer=0, **kwargs):
        """Add a box-and-whisker plot."""
        self._add(
            {"x": x, "layer": layer, "plot_type": "boxplot", "kwargs": kwargs},
            layer,
        )

    def violinplot(self, dataset, layer=0, **kwargs):
        """Add a violin plot."""
        self._add(
            {
                "dataset": dataset,
                "layer": layer,
                "plot_type": "violinplot",
                "kwargs": kwargs,
            },
            layer,
        )

    def eventplot(self, positions, layer=0, **kwargs):
        """Add an event/rug plot."""
        self._add(
            {
                "positions": positions,
                "layer": layer,
                "plot_type": "eventplot",
                "kwargs": kwargs,
            },
            layer,
        )

    def contour(self, x, y=None, z=None, layer=0, **kwargs):
        """Add contour lines for a 2D scalar field.

        ``contour(da)`` accepts a 2-D ``xarray.DataArray`` like
        :meth:`pcolormesh`, but adds no colorbar by default.
        """
        if xarray_support.is_dataarray(x):
            if y is not None or z is not None:
                raise TypeError("contour(da) takes no y or z data")
            self._mesh_dataarray(self.contour, x, layer, kwargs, add_colorbar=False)
            return
        if y is None or z is None:
            raise TypeError("contour(x, y, z) requires x, y and z data")
        self._add(
            {
                "x": x,
                "y": y,
                "z": np.asarray(z),
                "layer": layer,
                "plot_type": "contour",
                "kwargs": kwargs,
            },
            layer,
        )

    def contourf(self, x, y=None, z=None, layer=0, **kwargs):
        """Add filled contours for a 2D scalar field.

        ``contourf(da)`` accepts a 2-D ``xarray.DataArray`` like
        :meth:`pcolormesh`.
        """
        if xarray_support.is_dataarray(x):
            if y is not None or z is not None:
                raise TypeError("contourf(da) takes no y or z data")
            self._mesh_dataarray(self.contourf, x, layer, kwargs, add_colorbar=True)
            return
        if y is None or z is None:
            raise TypeError("contourf(x, y, z) requires x, y and z data")
        self._add(
            {
                "x": x,
                "y": y,
                "z": np.asarray(z),
                "layer": layer,
                "plot_type": "contourf",
                "kwargs": kwargs,
            },
            layer,
        )

    def pcolormesh(self, x, y=None, z=None, layer=0, **kwargs):
        """Add a pseudocolor mesh.

        ``pcolormesh(da)`` with a 2-D ``xarray.DataArray`` uses its coordinates.
        Axes are labelled from its attributes and the title from its
        single-value coordinates, unless already set. ``xcoord=``/``ycoord=``
        pick the dimension or coordinate for each axis (2-D coordinates give
        a curvilinear mesh), and a labelled colorbar is added unless
        ``add_colorbar=False``. See :meth:`_mesh_dataarray` for colors.
        """
        if xarray_support.is_dataarray(x):
            if y is not None or z is not None:
                raise TypeError("pcolormesh(da) takes no y or z data")
            self._mesh_dataarray(self.pcolormesh, x, layer, kwargs)
            return
        if y is None or z is None:
            raise TypeError("pcolormesh(x, y, z) requires x, y and z data")
        self._add(
            {
                "x": x,
                "y": y,
                "z": np.asarray(z),
                "layer": layer,
                "plot_type": "pcolormesh",
                "kwargs": kwargs,
            },
            layer,
        )

    def hexbin(self, x, y, layer=0, **kwargs):
        """Add a hexagonal bin density plot."""
        self._add(
            {
                "x": np.asarray(x),
                "y": np.asarray(y),
                "layer": layer,
                "plot_type": "hexbin",
                "kwargs": kwargs,
            },
            layer,
        )

    def matshow(self, data, layer=0, **kwargs):
        """Display a matrix with matrix-oriented axes."""
        self._add(
            {
                "data": np.asarray(data),
                "layer": layer,
                "plot_type": "matshow",
                "kwargs": kwargs,
            },
            layer,
        )

    def quiver(self, x, y, u, v, layer=0, **kwargs):
        """Add a vector field."""
        self._add(
            {
                "x": x,
                "y": y,
                "u": u,
                "v": v,
                "layer": layer,
                "plot_type": "quiver",
                "kwargs": kwargs,
            },
            layer,
        )

    def triplot(self, x, y, triangles=None, layer=0, **kwargs):
        """Add an unstructured triangular grid."""
        self._add(
            {
                "x": x,
                "y": y,
                "triangles": triangles,
                "layer": layer,
                "plot_type": "triplot",
                "kwargs": kwargs,
            },
            layer,
        )

    def tripcolor(self, x, y, c, triangles=None, layer=0, **kwargs):
        """Add a colored unstructured triangular grid."""
        self._add(
            {
                "x": x,
                "y": y,
                "c": c,
                "triangles": triangles,
                "layer": layer,
                "plot_type": "tripcolor",
                "kwargs": kwargs,
            },
            layer,
        )

    def tricontour(self, x, y, z, triangles=None, layer=0, **kwargs):
        """Add contour lines on an unstructured triangular grid."""
        self._add(
            {
                "x": x,
                "y": y,
                "z": z,
                "triangles": triangles,
                "layer": layer,
                "plot_type": "tricontour",
                "kwargs": kwargs,
            },
            layer,
        )

    def tricontourf(self, x, y, z, triangles=None, layer=0, **kwargs):
        """Add filled contours on an unstructured triangular grid."""
        self._add(
            {
                "x": x,
                "y": y,
                "z": z,
                "triangles": triangles,
                "layer": layer,
                "plot_type": "tricontourf",
                "kwargs": kwargs,
            },
            layer,
        )

    def streamplot(self, x, y, u, v, layer=0, **kwargs):
        """Add streamlines for a 2D vector field."""
        self._add(
            {
                "x": x,
                "y": y,
                "u": u,
                "v": v,
                "layer": layer,
                "plot_type": "streamplot",
                "kwargs": kwargs,
            },
            layer,
        )

    def pcolor(self, x, y, z, layer=0, **kwargs):
        """Add a pseudocolor plot."""
        self._add(
            {
                "x": x,
                "y": y,
                "z": np.asarray(z),
                "layer": layer,
                "plot_type": "pcolor",
                "kwargs": kwargs,
            },
            layer,
        )

    def pcolorfast(self, x, y, z, layer=0, **kwargs):
        """Add a fast pseudocolor plot."""
        self._add(
            {
                "x": x,
                "y": y,
                "z": np.asarray(z),
                "layer": layer,
                "plot_type": "pcolorfast",
                "kwargs": kwargs,
            },
            layer,
        )

    def spy(self, matrix, layer=0, **kwargs):
        """Visualize the sparsity pattern of a matrix."""
        self._add(
            {"matrix": matrix, "layer": layer, "plot_type": "spy", "kwargs": kwargs},
            layer,
        )

    def table(self, cellText=None, layer=0, **kwargs):
        """Add a table annotation to the axes."""
        self._add(
            {
                "cellText": cellText,
                "layer": layer,
                "plot_type": "table",
                "kwargs": kwargs,
            },
            layer,
        )

    def add_table(self, cellText=None, layer=0, **kwargs):
        """Matplotlib-style alias for ``table``."""
        self.table(cellText=cellText, layer=layer, **kwargs)

    def gantt(self, tasks, start_times, durations, layer=0, **kwargs):
        """
        Add a Gantt chart to the subplot.

        Parameters:
        tasks (array-like): Task names or labels (y-axis).
        start_times (array-like): Start times for each task (x-axis).
        durations (array-like): Duration of each task.
        layer (int): Layer index (default 0).
        **kwargs: Additional keyword arguments forwarded to the backend
            (e.g., color, alpha, edgecolor, label).
        """
        ld = {
            "tasks": list(tasks),
            "start_times": np.array(start_times),
            "durations": np.array(durations),
            "layer": layer,
            "plot_type": "gantt",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def flame_chart(self, labels, parents, values, start_times=None, layer=0, **kwargs):
        """
        Add a flame chart to the subplot for hierarchical profiling data.

        Parameters:
        labels (array-like): Labels for each stack frame/function.
        parents (array-like): Parent indices for each frame (None for root, or index of parent).
        values (array-like): Duration/sample count for each frame.
        start_times (array-like, optional): Start times for each frame. If None, computed from hierarchy.
        layer (int): Layer index (default 0).
        **kwargs: Additional keyword arguments forwarded to the backend
            (e.g., colormap, colors, edgecolor, label). ``colormap`` accepts a
            Matplotlib colormap name or a Plotly colorscale name on either
            backend; ``colors`` sets an explicit color per frame, which colors
            frames by region rather than by stack depth.
        """
        ld = {
            "labels": list(labels),
            "parents": list(parents),
            "values": np.array(values),
            "start_times": np.array(start_times) if start_times is not None else None,
            "layer": layer,
            "plot_type": "flame_chart",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def axhline(self, y=0, layer=0, **kwargs):
        """
        Add a horizontal line spanning the full width of the axes.

        Parameters:
        y (float): Y-coordinate of the line (default 0).
        **kwargs: Additional keyword arguments (e.g., color, linestyle, label).
            ``xmin`` and ``xmax`` are fractions of the width of the axes.
        """
        ld = {
            "y": y,
            "layer": layer,
            "plot_type": "axhline",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def axvline(self, x=0, layer=0, **kwargs):
        """
        Add a vertical line spanning the full height of the axes.

        Parameters:
        x (float): X-coordinate of the line (default 0).
        **kwargs: Additional keyword arguments (e.g., color, linestyle, label).
            ``ymin`` and ``ymax`` are fractions of the height of the axes.
        """
        ld = {
            "x": x,
            "layer": layer,
            "plot_type": "axvline",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def set_xlabel(self, label: str, **kwargs):
        """Set the x-axis label and its text properties."""
        self._xlabel = label
        self._xlabel_kwargs = dict(kwargs)

    def set_ylabel(self, label: str, **kwargs):
        """Set the y-axis label and its text properties."""
        self._ylabel = label
        self._ylabel_kwargs = dict(kwargs)

    def set_title(self, title: str, **kwargs):
        """Set the subplot title and its text properties."""
        self._title = title
        self._title_kwargs = dict(kwargs)

    def set_xlim(self, left=None, right=None):
        """Set the x-axis limits."""
        if left is not None:
            self._xmin = left
        if right is not None:
            self._xmax = right

    def set_ylim(self, bottom=None, top=None):
        """Set the y-axis limits."""
        if bottom is not None:
            self._ymin = bottom
        if top is not None:
            self._ymax = top

    def set_grid(self, visible: bool = True):
        """Show or hide the grid."""
        self._grid = visible
        if hasattr(self, "_import_grid"):
            self._import_grid_edited = True

    def tick_params(self, **kwargs):
        """Configure tick appearance using Matplotlib-style keyword arguments."""
        self._tick_params = dict(kwargs)

    def set_legend(self, visible: bool = True, **kwargs):
        """Show or hide the legend."""
        self._legend = visible
        self._legend_kwargs = dict(kwargs)

    def set_xscale(self, scale: str, **kwargs):
        """Set the x-axis scale type: 'linear', 'log', or 'symlog'.

        ``kwargs`` are Matplotlib's options of the scale, e.g. ``linthresh``
        and ``linscale`` of ``"symlog"`` or ``base`` of ``"log"``. They apply
        to the Matplotlib and TikZ output; the other backends draw the scale
        with their own defaults.
        """
        self._xaxis_scale = scale
        self._xaxis_scale_kwargs = dict(kwargs)
        if hasattr(self, "_import_scales"):
            self._import_xscale_edited = True

    def set_yscale(self, scale: str, **kwargs):
        """Set the y-axis scale type: 'linear', 'log', or 'symlog'.

        ``kwargs`` are Matplotlib's options of the scale, see :meth:`set_xscale`.
        """
        self._yaxis_scale = scale
        self._yaxis_scale_kwargs = dict(kwargs)
        if hasattr(self, "_import_scales"):
            self._import_yscale_edited = True

    def set_axis_off(self):
        """Hide the axis frame, ticks, and labels."""
        self._axis_off = True

    def set_axis_on(self):
        """Show the axis frame, ticks, and labels."""
        self._axis_off = False

    def set_axisbelow(self, state=True):
        """Set whether axis gridlines and ticks are drawn below plot data."""
        self._axisbelow = state

    def set_facecolor(self, color):
        """Set the subplot background color."""
        self._facecolor = color

    def set_frame_on(self, state):
        self._frame_on = state

    def set_visible(self, state):
        self._visible = state

    def set_alpha(self, alpha):
        self._alpha = alpha

    def set_zorder(self, zorder):
        self._zorder = zorder

    def set_rasterized(self, rasterized):
        self._rasterized = rasterized

    def set_autoscale_on(self, enable):
        self._autoscale_on = enable

    def set_autoscalex_on(self, enable):
        self._autoscalex_on = enable

    def set_autoscaley_on(self, enable):
        self._autoscaley_on = enable

    def set_xbound(self, lower=None, upper=None):
        self.set_xlim(lower, upper)

    def set_ybound(self, lower=None, upper=None):
        self.set_ylim(lower, upper)

    def set_xmargin(self, margin):
        self._xmargin = margin

    def set_ymargin(self, margin):
        self._ymargin = margin

    def get_adjustable(self):
        return self._adjustable

    def get_anchor(self):
        return self._anchor

    def get_alpha(self):
        return self._alpha

    def get_box_aspect(self):
        return self._box_aspect

    def get_facecolor(self):
        return self._facecolor

    def get_frame_on(self):
        return self._frame_on

    def get_legend(self):
        return self._legend

    def get_rasterization_zorder(self):
        return self._rasterization_zorder

    def get_rasterized(self):
        return self._rasterized

    def get_visible(self):
        return self._visible

    def get_zorder(self):
        return self._zorder

    def get_xbound(self):
        return self._xmin, self._xmax

    def get_ybound(self):
        return self._ymin, self._ymax

    def get_xmargin(self):
        return self._xmargin

    def get_ymargin(self):
        return self._ymargin

    def margins(self, *args, **kwargs):
        """Set x/y data margins using Matplotlib-style arguments."""
        self._margins = {"args": args, **kwargs}

    def invert_xaxis(self):
        """Invert the x-axis direction; a second call turns it back."""
        self._invert_xaxis = not self._invert_xaxis

    def invert_yaxis(self):
        """Invert the y-axis direction; a second call turns it back."""
        self._invert_yaxis = not self._invert_yaxis

    def minorticks_on(self):
        """Enable minor ticks."""
        self._minorticks = True

    def minorticks_off(self):
        """Disable minor ticks."""
        self._minorticks = False

    def locator_params(self, **kwargs):
        """Set axis locator parameters."""
        self._locator_params = dict(kwargs)

    def ticklabel_format(self, **kwargs):
        """Configure tick-label numeric formatting."""
        self._ticklabel_format = dict(kwargs)

    def set_xticks(self, ticks, labels=None, **kwargs):
        """Set x-axis tick positions, labels, and label properties.

        Keyword arguments are forwarded to the plotting backend. For example,
        ``rotation=45`` rotates the tick labels in the Matplotlib and Plotly
        backends.
        """
        self._xticks = list(ticks)
        self._xticklabels = list(labels) if labels is not None else None
        self._xtick_kwargs = dict(kwargs)

    def set_yticks(self, ticks, labels=None, **kwargs):
        """Set y-axis tick positions, labels, and label properties."""
        self._yticks = list(ticks)
        self._yticklabels = list(labels) if labels is not None else None
        self._ytick_kwargs = dict(kwargs)

    def set_aspect(self, aspect):
        """Set the axes aspect ratio: 'equal', 'auto', or a float."""
        self._aspect = aspect

    def set_adjustable(self, adjustable):
        self._adjustable = adjustable

    def set_anchor(self, anchor):
        self._anchor = anchor

    def set_fc(self, color):
        self.set_facecolor(color)

    def set(self, **kwargs):
        """Set common axes properties using Matplotlib-style names."""
        handlers = {
            "title": self.set_title,
            "xlabel": self.set_xlabel,
            "ylabel": self.set_ylabel,
            "xlim": lambda value: self.set_xlim(*value),
            "ylim": lambda value: self.set_ylim(*value),
            "xscale": self.set_xscale,
            "yscale": self.set_yscale,
            "facecolor": self.set_facecolor,
            "fc": self.set_fc,
            "aspect": self.set_aspect,
            "adjustable": self.set_adjustable,
            "anchor": self.set_anchor,
            "visible": self.set_visible,
            "alpha": self.set_alpha,
            "zorder": self.set_zorder,
        }
        for name, value in kwargs.items():
            if name not in handlers:
                raise AttributeError(f"Unknown LinePlot property: {name}")
            handlers[name](value)
        return kwargs

    def update(self, kwargs):
        return self.set(**dict(kwargs))

    def xaxis_inverted(self):
        return self._invert_xaxis

    def yaxis_inverted(self):
        return self._invert_yaxis

    def axis(self, *args, **kwargs):
        """Set Matplotlib-style axis limits or modes."""
        self._axis_settings = {"args": args, **kwargs}

    def autoscale(self, enable=True, axis="both", tight=None):
        """Configure autoscaling of one or both axes."""
        self._autoscale_settings = {
            "enable": enable,
            "axis": axis,
            "tight": tight,
        }

    def autoscale_view(self, tight=None, scalex=True, scaley=True):
        """Configure autoscaling using the current data limits."""
        self._autoscale_view_settings = {
            "tight": tight,
            "scalex": scalex,
            "scaley": scaley,
        }

    def relim(self, visible_only=False):
        """Recompute data limits before autoscaling."""
        self._relim_settings = {"visible_only": visible_only}

    def set_box_aspect(self, aspect):
        """Set the physical height-to-width ratio of the axes box."""
        self._box_aspect = aspect

    def secondary_xaxis(self, location="top", functions=None, **kwargs):
        """Add a Matplotlib secondary x-axis using forward/inverse functions."""
        self._secondary_xaxis_settings = {
            "location": location,
            "functions": functions,
            "kwargs": kwargs,
        }

    def secondary_yaxis(self, location="right", functions=None, **kwargs):
        """Add a Matplotlib secondary y-axis using forward/inverse functions."""
        self._secondary_yaxis_settings = {
            "location": location,
            "functions": functions,
            "kwargs": kwargs,
        }

    def semilogx(self, x, y, layer=0, **kwargs):
        """Add a line while using a logarithmic x-axis."""
        self.set_xscale("log")
        self.plot(x, y, layer=layer, **kwargs)

    def semilogy(self, x, y, layer=0, **kwargs):
        """Add a line while using a logarithmic y-axis."""
        self.set_yscale("log")
        self.plot(x, y, layer=layer, **kwargs)

    def loglog(self, x, y, layer=0, **kwargs):
        """Add a line while using logarithmic x- and y-axes."""
        self.set_xscale("log")
        self.set_yscale("log")
        self.plot(x, y, layer=layer, **kwargs)

    def set_xticklabels(self, labels, **kwargs):
        """Set x tick labels and their text properties."""
        self._xticklabels = list(labels)
        self._xticklabel_kwargs = dict(kwargs)

    def set_yticklabels(self, labels, **kwargs):
        """Set y tick labels and their text properties."""
        self._yticklabels = list(labels)
        self._yticklabel_kwargs = dict(kwargs)

    def fill_between(self, x, y1, y2=0, layer=0, **kwargs):
        """
        Fill the region between two curves.

        Parameters:
        x (array-like): X-axis data.
        y1 (array-like): Upper boundary.
        y2 (array-like or scalar): Lower boundary (default 0).
        layer (int): Layer index.
        **kwargs: Forwarded to the backend (e.g., color, alpha, label).
        """
        ld = {
            "x": np.array(x),
            "y1": np.array(y1) if not np.isscalar(y1) else y1,
            "y2": np.array(y2) if not np.isscalar(y2) else y2,
            "layer": layer,
            "plot_type": "fill_between",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def fill(self, *args, layer=0, **kwargs):
        """Fill one or more polygonal regions."""
        self._add(
            {"args": args, "layer": layer, "plot_type": "fill", "kwargs": kwargs},
            layer,
        )

    def fill_betweenx(self, y, x1, x2=0, layer=0, **kwargs):
        """Fill the area between two x-boundaries along y."""
        self._add(
            {
                "y": np.array(y),
                "x1": np.array(x1) if not np.isscalar(x1) else x1,
                "x2": np.array(x2) if not np.isscalar(x2) else x2,
                "layer": layer,
                "plot_type": "fill_betweenx",
                "kwargs": kwargs,
            },
            layer,
        )

    def errorbar(self, x, y, yerr=None, xerr=None, layer=0, **kwargs):
        """
        Add a line plot with error bars.

        Parameters:
        x (array-like): X-axis data.
        y (array-like): Y-axis data.
        yerr (array-like or scalar, optional): Y-axis error.
        xerr (array-like or scalar, optional): X-axis error.
        layer (int): Layer index.
        **kwargs: Forwarded to the backend (e.g., color, fmt, capsize, label). ``fmt`` is
            a format string as in ``plot``, or ``"none"`` for the error bars alone; a
            keyword wins over the same setting in it.
        """
        if not draws_bars_only(kwargs):
            fmt = kwargs.pop("fmt", None)
            kwargs = {name: v for name, v in kwargs.items() if v is not None}
            kwargs = apply_plot_format(fmt or None, kwargs)
        ld = {
            "x": np.array(x),
            "y": np.array(y),
            "yerr": yerr,
            "xerr": xerr,
            "layer": layer,
            "plot_type": "errorbar",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def hlines(self, y, xmin, xmax, layer=0, **kwargs):
        """
        Draw horizontal lines at each y from xmin to xmax.

        Parameters:
        y (float or array-like): Y positions.
        xmin, xmax (float or array-like): Start and end of each line.
        **kwargs: Forwarded to the backend (e.g., colors, linestyles, label).
        """
        ld = {
            "y": y,
            "xmin": xmin,
            "xmax": xmax,
            "layer": layer,
            "plot_type": "hlines",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def vlines(self, x, ymin, ymax, layer=0, **kwargs):
        """
        Draw vertical lines at each x from ymin to ymax.

        Parameters:
        x (float or array-like): X positions.
        ymin, ymax (float or array-like): Start and end of each line.
        **kwargs: Forwarded to the backend (e.g., colors, linestyles, label).
        """
        ld = {
            "x": x,
            "ymin": ymin,
            "ymax": ymax,
            "layer": layer,
            "plot_type": "vlines",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def axvspan(self, xmin, xmax, layer=0, **kwargs):
        """Add a vertical shaded span across the axes.

        ``ymin`` and ``ymax`` among the ``kwargs`` are fractions of the height.
        """
        self._add(
            {
                "xmin": xmin,
                "xmax": xmax,
                "layer": layer,
                "plot_type": "axvspan",
                "kwargs": kwargs,
            },
            layer,
        )

    def axhspan(self, ymin, ymax, layer=0, **kwargs):
        """Add a horizontal shaded span across the axes.

        ``xmin`` and ``xmax`` among the ``kwargs`` are fractions of the width.
        """
        self._add(
            {
                "ymin": ymin,
                "ymax": ymax,
                "layer": layer,
                "plot_type": "axhspan",
                "kwargs": kwargs,
            },
            layer,
        )

    def arrow(self, x, y, dx, dy, layer=0, **kwargs):
        """Add an arrow to the axes."""
        self._add(
            {
                "x": x,
                "y": y,
                "dx": dx,
                "dy": dy,
                "layer": layer,
                "plot_type": "arrow",
                "kwargs": kwargs,
            },
            layer,
        )

    def axline(self, xy1, xy2=None, slope=None, layer=0, **kwargs):
        """Add an infinitely extending line through one or two points."""
        self._add(
            {
                "xy1": xy1,
                "xy2": xy2,
                "slope": slope,
                "layer": layer,
                "plot_type": "axline",
                "kwargs": kwargs,
            },
            layer,
        )

    def annotate(self, text, xy, xytext=None, layer=0, **kwargs):
        """
        Add a text annotation, optionally with an arrow.

        Parameters:
        text (str): Annotation text.
        xy (tuple): (x, y) position to annotate.
        xytext (tuple, optional): (x, y) position for the text. Default: at ``xy``.
        **kwargs: Forwarded to ax.annotate (e.g., arrowprops, fontsize, color,
            ha, va). There is an arrow only with ``arrowprops``, which can be
            empty. With ``textcoords="offset points"``, ``xytext`` is the
            distance from ``xy``. Plotly draws the heads, color and width of
            ``arrowprops``, but every arrow straight and solid, and refuses
            brackets and wedges.
        """
        ld = {
            "text": text,
            "xy": xy,
            "xytext": xytext,
            "layer": layer,
            "plot_type": "annotate",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def text(self, x, y, s, layer=0, **kwargs):
        """
        Add a text label at position (x, y).

        Parameters:
        x, y (float): Position.
        s (str): Text string.
        **kwargs: Forwarded to ax.text (e.g., fontsize, color, ha, va).
            ``transform`` names the coordinates of (x, y): ``"data"`` (the
            default), ``"axes"`` (fractions of the subplot, (0, 0) its lower
            left corner) or ``"figure"`` (fractions of the figure). A
            Matplotlib transform is passed on to the Matplotlib backend.
        """
        ld = {
            "x": x,
            "y": y,
            "s": s,
            "layer": layer,
            "plot_type": "text",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def _imshow_xyz(self, x, y, z, layer=0, **kwargs):
        self.add_imshow(z, layer=layer, **kwargs)

    def add_imshow(self, data, layer=0, **kwargs):
        """Add an image.

        ``add_imshow(da)`` with a 2-D ``xarray.DataArray`` places the image by
        its evenly spaced coordinates (``origin="lower"``) and otherwise
        behaves like :meth:`pcolormesh` with a DataArray.
        """
        if xarray_support.is_dataarray(data):
            mesh = self._mesh_of(data, dict(kwargs), "imshow")
            if mesh.curvilinear:
                raise ValueError(
                    "imshow() cannot draw on 2-D coordinates; use pcolormesh() instead"
                )
            kwargs.setdefault("origin", "lower")
            kwargs.setdefault(
                "extent",
                xarray_support.image_extent(mesh.x, mesh.y, mesh.xname, mesh.yname),
            )
            self._mesh_dataarray(self._imshow_xyz, data, layer, kwargs, name="imshow")
            return
        ld = {
            "data": np.asanyarray(data).copy(),
            "layer": layer,
            "plot_type": "imshow",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def imshow(self, data, layer=0, **kwargs):
        """Matplotlib-style alias for :meth:`add_imshow`."""
        self.add_imshow(data, layer=layer, **kwargs)

    def add_image(self, data, layer=0, **kwargs):
        """Matplotlib-style alias for ``imshow``."""
        self.add_imshow(data, layer=layer, **kwargs)

    def add_patch(self, patch, layer=0, **kwargs):
        ld = {
            "patch": patch,
            "layer": layer,
            "plot_type": "patch",
            "kwargs": kwargs,
        }
        self._add(ld, layer)

    def add_colorbar(self, label="", layer=0, **kwargs):
        cb = {
            "label": label,
            "layer": layer,
            "plot_type": "colorbar",
            "kwargs": kwargs,
        }
        self._add(cb, layer)

    @property
    def layers(self):
        layers = []
        for layer_name, layer_lines in self.layered_line_data.items():
            layers.append(layer_name)
        return layers

    @staticmethod
    def _tag_matplotlib_artists(ax, artists_before, meta):
        """Set ``gid`` on every artist added since ``artists_before``."""
        if artists_before is None:
            return
        for artist in ax.get_children():
            if id(artist) in artists_before:
                continue
            try:
                artist.set_gid(str(meta))
            except AttributeError:
                continue

    @property
    def _move(self):
        """The shift and scale of the data of this subplot."""
        return Move(self._xshift, self._yshift, self._xscale, self._yscale)

    def _matplotlib_boxplot(self, ax, line):
        kwargs = line["kwargs"]
        horizontal = is_horizontal(kwargs)
        axis = "y" if horizontal else "x"
        before = getattr(ax.dataLim, f"interval{axis}").copy()
        drawn = ax.boxplot(line["x"], **kwargs)
        scale = abs(self._yscale if horizontal else self._xscale)
        if scale == 1 or not kwargs.get("manage_ticks", True):
            return
        # Matplotlib leaves 0.5 beside the boxes, whose distance is the scale here
        positions = np.asarray(kwargs["positions"], dtype=float)
        for median, position in zip(drawn["medians"], positions, strict=True):
            getattr(median.sticky_edges, axis)[:] = [
                position - 0.5 * scale,
                position + 0.5 * scale,
            ]
        room = max(0.5 * scale, np.max(kwargs["widths"]) / 2)
        getattr(ax.dataLim, f"interval{axis}")[:] = (
            min(before[0], positions.min() - room),
            max(before[1], positions.max() + room),
        )

    def _matplotlib_spy(self, ax, line):
        kwargs = dict(line["kwargs"])
        markers = (
            kwargs.get("marker") is not None
            or kwargs.get("markersize") is not None
            or hasattr(line["matrix"], "tocoo")
        )
        extent = kwargs.pop("extent", None) if markers else None
        drawn = ax.spy(line["matrix"], **kwargs)
        if extent is not None:  # markers have no extent
            move = self._move
            x, y = drawn.get_data()
            drawn.set_data(move.x.place(x), move.y.place(y))
            ax.set_xlim(extent[:2])
            ax.set_ylim(extent[2:])

    def plot_matplotlib(
        self,
        ax,
        layers=None,
        verbose: bool = False,
    ):
        """
        Plot all lines on the provided axis.

        Parameters:
        ax (matplotlib.axes.Axes): Axis on which to plot the lines.
        """
        im = None
        self._figure_colorbar = None
        self._import_rendered_artists = {}
        if hasattr(self, "_import_projection_artist_ids"):
            for name, identifiers in self._import_projection_artist_ids.items():
                for identifier, artist in zip(identifiers, getattr(ax, name)):
                    self._import_rendered_artists[identifier] = [artist]
        if hasattr(self, "_import_axis_state"):
            from maxplotlib.backends.matplotlib.import_state import apply_axis_state

            apply_axis_state(ax, self._import_axis_state, units=False)
        contour_sets = []
        move = self._move
        moved_transform = (
            {} if move.is_identity else {"transform": move.transform() + ax.transData}
        )
        for layer_name, layer_lines in self.layered_line_data.items():
            if layers is not None and layer_name not in layers:
                continue
            for given_line in layer_lines:
                line = move.line(given_line)
                artists_before = (
                    set(map(id, ax.get_children()))
                    if line.get("meta") is not None or "source_artist_id" in line
                    else None
                )
                if line["plot_type"] == "matplotlib_artist":
                    line["snapshot"].draw(ax, **line["kwargs"])
                elif line["plot_type"] == "plot":
                    ax.plot(
                        line["x"],
                        line["y"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "scatter":
                    # "colorbar" mirrors the same Plotly-only flag used by
                    # contour/pcolormesh/etc.; Matplotlib shows a colorbar via
                    # a separate colorbar() call, not a scatter() kwarg.
                    scatter_kwargs = {
                        k: v for k, v in line["kwargs"].items() if k != "colorbar"
                    }
                    im = ax.scatter(
                        line["x"],
                        line["y"],
                        **scatter_kwargs,
                    )
                elif line["plot_type"] == "bar":
                    ax.bar(
                        line["x"],
                        line["height"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "barh":
                    ax.barh(
                        line["y"],
                        line["width"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "hist":
                    ax.hist(line["x"], bins=line["bins"], **line["kwargs"])
                elif line["plot_type"] == "step":
                    ax.step(
                        line["x"],
                        line["y"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "stairs":
                    ax.stairs(
                        line["values"],
                        edges=line["edges"],
                        baseline=line["baseline"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "broken_barh":
                    ax.broken_barh(line["xranges"], line["yrange"], **line["kwargs"])
                elif line["plot_type"] == "pie":
                    ax.pie(line["x"], **line["kwargs"])
                elif line["plot_type"] == "stem":
                    ax.stem(line["x"], line["y"], **line["kwargs"])
                elif line["plot_type"] == "stackplot":
                    base = line.get("base", 0)
                    stack_kwargs = dict(line["kwargs"])
                    if base != 0:
                        stack_kwargs["transform"] = (
                            Affine2D().translate(0, base) + ax.transData
                        )
                    areas = ax.stackplot(line["x"], *line["ys"], **stack_kwargs)
                    if base != 0:
                        areas[0].sticky_edges.y[:] = [base]
                elif line["plot_type"] == "boxplot":
                    self._matplotlib_boxplot(ax, line)
                elif line["plot_type"] == "violinplot":
                    ax.violinplot(line["dataset"], **line["kwargs"])
                elif line["plot_type"] == "eventplot":
                    ax.eventplot(line["positions"], **line["kwargs"])
                elif line["plot_type"] in ("contour", "contourf"):
                    im = getattr(ax, line["plot_type"])(
                        line["x"], line["y"], line["z"], **_mpl_mappable_kwargs(line)
                    )
                    contour_sets.append(im)
                elif line["plot_type"] == "pcolormesh":
                    im = ax.pcolormesh(
                        line["x"], line["y"], line["z"], **_mpl_mappable_kwargs(line)
                    )
                elif line["plot_type"] == "hexbin":
                    im = ax.hexbin(line["x"], line["y"], **_mpl_mappable_kwargs(line))
                elif line["plot_type"] == "matshow":
                    im = ax.matshow(line["data"], **_mpl_mappable_kwargs(line))
                elif line["plot_type"] == "quiver":
                    # Arrows with angles="uv" have their direction on the screen
                    angles = line["kwargs"].get("angles")  # or an array
                    follows_data = isinstance(angles, str) and angles == "xy"
                    vectors = line if follows_data else given_line
                    ax.quiver(
                        line["x"],
                        line["y"],
                        vectors["u"],
                        vectors["v"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "triplot":
                    import matplotlib.tri as mtri

                    triangulation = mtri.Triangulation(
                        line["x"], line["y"], triangles=line["triangles"]
                    )
                    ax.triplot(triangulation, **line["kwargs"])
                elif line["plot_type"] == "tripcolor":
                    import matplotlib.tri as mtri

                    triangulation = mtri.Triangulation(
                        line["x"], line["y"], triangles=line["triangles"]
                    )
                    im = ax.tripcolor(
                        triangulation, line["c"], **_mpl_mappable_kwargs(line)
                    )
                elif line["plot_type"] == "tricontour":
                    import matplotlib.tri as mtri

                    triangulation = mtri.Triangulation(
                        line["x"], line["y"], triangles=line["triangles"]
                    )
                    ax.tricontour(triangulation, line["z"], **line["kwargs"])
                elif line["plot_type"] == "tricontourf":
                    import matplotlib.tri as mtri

                    triangulation = mtri.Triangulation(
                        line["x"], line["y"], triangles=line["triangles"]
                    )
                    ax.tricontourf(triangulation, line["z"], **line["kwargs"])
                elif line["plot_type"] == "streamplot":
                    ax.streamplot(
                        line["x"], line["y"], line["u"], line["v"], **line["kwargs"]
                    )
                elif line["plot_type"] == "pcolor":
                    im = ax.pcolor(
                        line["x"], line["y"], line["z"], **_mpl_mappable_kwargs(line)
                    )
                elif line["plot_type"] == "pcolorfast":
                    im = ax.pcolorfast(
                        line["x"], line["y"], line["z"], **_mpl_mappable_kwargs(line)
                    )
                elif line["plot_type"] == "spy":
                    self._matplotlib_spy(ax, line)
                elif line["plot_type"] == "table":
                    ax.table(cellText=line["cellText"], **line["kwargs"])
                elif line["plot_type"] == "gantt":
                    tasks = line["tasks"]
                    start_times = line["start_times"]
                    durations = line["durations"]
                    y_positions = np.arange(len(tasks))
                    ax.barh(y_positions, durations, left=start_times, **line["kwargs"])
                    ax.set_yticks(y_positions)
                    ax.set_yticklabels(tasks)
                elif line["plot_type"] == "flame_chart":
                    labels = line["labels"]
                    parents = line["parents"]
                    values = line["values"]
                    start_times = line["start_times"]

                    # Calculate depth levels and positions
                    n = len(labels)
                    depths = np.zeros(n, dtype=int)
                    if start_times is None:
                        start_times = np.zeros(n)
                    else:
                        start_times = np.asarray(start_times)

                    # Calculate depths based on parent relationships
                    for i in range(n):
                        if parents[i] is None:
                            depths[i] = 0
                        else:
                            parent_idx = (
                                parents[i]
                                if isinstance(parents[i], int)
                                else list(labels).index(parents[i])
                            )
                            depths[i] = depths[parent_idx] + 1

                    # Draw rectangles for each frame
                    import matplotlib.patches as mpatches

                    max_depth = depths.max() + 1
                    frame_colors = _flame_frame_colors(
                        line["kwargs"], depths, n, css=False
                    )

                    is_wide = _wide_frames(start_times, values)
                    for i in range(n):
                        color = frame_colors[i]
                        rect = mpatches.Rectangle(
                            (start_times[i], depths[i]),
                            values[i],
                            0.9,
                            facecolor=color,
                            edgecolor=line["kwargs"].get("edgecolor", "black"),
                            linewidth=0.5,
                        )
                        ax.add_patch(rect)

                        # Add label if rectangle is wide enough
                        if is_wide[i]:
                            ax.text(
                                start_times[i] + values[i] / 2,
                                depths[i] + 0.45,
                                labels[i],
                                ha="center",
                                va="center",
                                fontsize=8,
                                color=(
                                    "white" if depths[i] / max_depth > 0.5 else "black"
                                ),
                            )

                    ax.set_ylim(-0.5, max_depth)
                    # patches do not autoscale the view; the subplot's own
                    # limits, if any, are applied afterwards
                    if n:
                        ends = np.concatenate([start_times, start_times + values])
                        ax.set_xlim(float(np.min(ends)), float(np.max(ends)))
                    ax.set_ylabel("Stack Depth")
                elif line["plot_type"] == "fill_between":
                    ax.fill_between(
                        line["x"],
                        line["y1"],
                        line["y2"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "fill_betweenx":
                    ax.fill_betweenx(
                        line["y"], line["x1"], line["x2"], **line["kwargs"]
                    )
                elif line["plot_type"] == "fill":
                    ax.fill(*line["args"], **line["kwargs"])
                elif line["plot_type"] == "errorbar":
                    ax.errorbar(
                        line["x"],
                        line["y"],
                        yerr=line["yerr"],
                        xerr=line["xerr"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "hlines":
                    ax.hlines(line["y"], line["xmin"], line["xmax"], **line["kwargs"])
                elif line["plot_type"] == "vlines":
                    ax.vlines(line["x"], line["ymin"], line["ymax"], **line["kwargs"])
                elif line["plot_type"] == "axvspan":
                    ax.axvspan(line["xmin"], line["xmax"], **line["kwargs"])
                elif line["plot_type"] == "axhspan":
                    ax.axhspan(line["ymin"], line["ymax"], **line["kwargs"])
                elif line["plot_type"] == "arrow":
                    # The width of the arrow is in data units too
                    ax.arrow(
                        given_line["x"],
                        given_line["y"],
                        given_line["dx"],
                        given_line["dy"],
                        **{**moved_transform, **line["kwargs"]},
                    )
                elif line["plot_type"] == "axline":
                    ax.axline(
                        line["xy1"],
                        xy2=line["xy2"],
                        slope=line["slope"],
                        **line["kwargs"],
                    )
                elif line["plot_type"] == "annotate":
                    ann_kwargs = dict(line["kwargs"])
                    if line["xytext"] is not None:
                        ann_kwargs["xytext"] = line["xytext"]
                    ax.annotate(line["text"], xy=line["xy"], **ann_kwargs)
                elif line["plot_type"] == "text":
                    text_kwargs = dict(line["kwargs"])
                    transform = text_kwargs.get("transform")
                    if isinstance(transform, str):
                        text_kwargs["transform"] = _named_transform(ax, transform)
                    ax.text(line["x"], line["y"], line["s"], **text_kwargs)
                elif line["plot_type"] == "axvline":
                    ax.axvline(x=line["x"], **line["kwargs"])
                elif line["plot_type"] == "axhline":
                    ax.axhline(y=line["y"], **line["kwargs"])
                elif line["plot_type"] == "imshow":
                    im = ax.imshow(
                        line["data"],
                        **_mpl_mappable_kwargs(line),
                    )
                elif line["plot_type"] == "patch":
                    # A copy, as an artist can be in one figure only
                    patch = copy.copy(line["patch"])
                    patch.set(
                        **{k: v for k, v in line["kwargs"].items() if k != "hovertext"}
                    )
                    if moved_transform and not patch.is_transform_set():
                        patch.set(**moved_transform)
                    ax.add_patch(patch)
                elif line["plot_type"] == "colorbar" and line.get("span_figure"):
                    # Drawn by the Canvas once every subplot exists.
                    self._figure_colorbar = (im, line["label"])
                elif line["plot_type"] == "colorbar":
                    # Shrinks ``ax`` to make room, so the label stays inside
                    # the figure.
                    ax.figure.colorbar(im, ax=ax, label=line["label"])

                if "source_artist_id" in line:
                    created = [
                        artist
                        for artist in ax.get_children()
                        if id(artist) not in artists_before
                    ]
                    for artist in created:
                        if "source_sticky_edges" in line:
                            artist.sticky_edges.x[:] = line["source_sticky_edges"][0]
                            artist.sticky_edges.y[:] = line["source_sticky_edges"][1]
                        if line.get("source_picker") is not None:
                            artist.set_picker(line["source_picker"])
                    if created:
                        self._import_rendered_artists.setdefault(
                            line["source_artist_id"], []
                        ).extend(created)
                if line.get("meta") is not None:
                    # Mirror the Plotly ``meta=`` tag onto the Matplotlib
                    # artists so callers can find them again by identity
                    # rather than by drawing order.
                    self._tag_matplotlib_artists(ax, artists_before, line["meta"])

        if hasattr(self, "_import_projection"):
            return
        if hasattr(self, "_import_axis_state"):
            apply_axis_state(ax, self._import_axis_state)
        if self._title is not None:
            ax.set_title(self._title, **self._title_kwargs)
        if self._xlabel:
            ax.set_xlabel(self._xlabel, **self._xlabel_kwargs)
        if self._ylabel:
            ax.set_ylabel(self._ylabel, **self._ylabel_kwargs)
        if self._legend and len(self.line_data) > 0:
            ax.legend(**self._legend_kwargs)
        if (
            not hasattr(self, "_import_grid")
            or self._grid != self._import_grid
            or getattr(self, "_import_grid_edited", False)
        ):
            ax.grid(self._grid)
        # Before the limits, which Matplotlib finds and checks for the scale of the axis
        if self._xaxis_scale is not None and (
            not hasattr(self, "_import_scales")
            or self._xaxis_scale != self._import_scales[0]
            or getattr(self, "_import_xscale_edited", False)
        ):
            ax.set_xscale(self._xaxis_scale, **self._xaxis_scale_kwargs)
        if self._yaxis_scale is not None and (
            not hasattr(self, "_import_scales")
            or self._yaxis_scale != self._import_scales[1]
            or getattr(self, "_import_yscale_edited", False)
        ):
            ax.set_yscale(self._yaxis_scale, **self._yaxis_scale_kwargs)
        if self._axis_settings:
            axis_settings = dict(self._axis_settings)
            axis_args = axis_settings.pop("args", ())
            if axis_args and not isinstance(axis_args[0], (str, bool)):
                xmin, xmax, ymin, ymax = axis_args[0]
                axis_args = (
                    [
                        *map(move.x.place, (xmin, xmax)),
                        *map(move.y.place, (ymin, ymax)),
                    ],
                    *axis_args[1:],
                )
            for name in axis_settings:
                if name in ("xmin", "xmax", "ymin", "ymax"):
                    axis = move.x if name[0] == "x" else move.y
                    axis_settings[name] = axis.place(axis_settings[name])
            ax.axis(*axis_args, **axis_settings)
        # Both ends in one call: one end at a time can meet the other on the way
        if self.xmin is not None or self.xmax is not None:
            ax.set_xlim(move.x.place(self.xmin), move.x.place(self.xmax))
        if self.ymin is not None or self.ymax is not None:
            ax.set_ylim(move.y.place(self.ymin), move.y.place(self.ymax))
        if self._xticks is not None:
            ax.set_xticks(
                move.x.place(self._xticks),
                labels=self._xticklabels,
                **self._xtick_kwargs,
            )
        if self._yticks is not None:
            ax.set_yticks(
                move.y.place(self._yticks),
                labels=self._yticklabels,
                **self._ytick_kwargs,
            )
        if self._xticklabels is not None and self._xticks is None:
            ax.set_xticklabels(self._xticklabels, **self._xticklabel_kwargs)
        if self._yticklabels is not None and self._yticks is None:
            ax.set_yticklabels(self._yticklabels, **self._yticklabel_kwargs)
        if self._tick_params:
            tick_params = dict(self._tick_params)
            # ``rotation`` is the neutral spelling accepted by every backend;
            # Matplotlib calls it ``labelrotation``.
            if "rotation" in tick_params:
                tick_params.setdefault("labelrotation", tick_params.pop("rotation"))
                tick_params.pop("rotation", None)
            ax.tick_params(**tick_params)
        if self._aspect is not None:
            ax.set_aspect(self._aspect)
        if self._adjustable is not None:
            ax.set_adjustable(self._adjustable)
        if self._anchor is not None:
            ax.set_anchor(self._anchor)
        if self._box_aspect is not None:
            ax.set_box_aspect(self._box_aspect)
        if self._axisbelow is not None:
            ax.set_axisbelow(self._axisbelow)
        if self._facecolor is not None:
            ax.set_facecolor(self._facecolor)
        if self._frame_on is not None:
            ax.set_frame_on(self._frame_on)
        if self._visible is not None:
            ax.set_visible(self._visible)
        if self._alpha is not None:
            ax.set_alpha(self._alpha)
        if self._zorder is not None:
            ax.set_zorder(self._zorder)
        if self._rasterized is not None:
            ax.set_rasterized(self._rasterized)
        if self._autoscale_on is not None:
            ax.set_autoscale_on(self._autoscale_on)
        if self._autoscalex_on is not None:
            ax.set_autoscalex_on(self._autoscalex_on)
        if self._autoscaley_on is not None:
            ax.set_autoscaley_on(self._autoscaley_on)
        if self._xmargin is not None:
            ax.set_xmargin(self._xmargin)
        if self._ymargin is not None:
            ax.set_ymargin(self._ymargin)
        if self._margins:
            margin_settings = dict(self._margins)
            margin_args = margin_settings.pop("args", ())
            ax.margins(*margin_args, **margin_settings)
        if self._invert_xaxis:
            ax.invert_xaxis()
        if self._invert_yaxis:
            ax.invert_yaxis()
        if self._minorticks is True:
            ax.minorticks_on()
        elif self._minorticks is False:
            ax.minorticks_off()
        if self._locator_params:
            ax.locator_params(**self._locator_params)
        if self._ticklabel_format:
            ax.ticklabel_format(**self._ticklabel_format)
        if self._axis_off:
            ax.set_axis_off()
        if self._relim_settings is not None:
            ax.relim(**self._relim_settings)
        if self._autoscale_settings is not None:
            ax.autoscale(**self._autoscale_settings)
        if self._autoscale_view_settings is not None:
            ax.autoscale_view(**self._autoscale_view_settings)
        if self._secondary_xaxis_settings is not None:
            settings = self._secondary_xaxis_settings
            secondary_kwargs = dict(settings["kwargs"])
            label = secondary_kwargs.pop("label", None)
            secondary = ax.secondary_xaxis(
                settings["location"],
                functions=settings["functions"],
                **secondary_kwargs,
            )
            if label:
                secondary.set_xlabel(label)
        if self._secondary_yaxis_settings is not None:
            settings = self._secondary_yaxis_settings
            secondary_kwargs = dict(settings["kwargs"])
            label = secondary_kwargs.pop("label", None)
            secondary = ax.secondary_yaxis(
                settings["location"],
                functions=settings["functions"],
                **secondary_kwargs,
            )
            if label:
                secondary.set_ylabel(label)
        if self._bar_label_kwargs is not None:
            for container in ax.containers:
                ax.bar_label(container, **self._bar_label_kwargs)
        if self._clabel_kwargs is not None:
            for contour_set in contour_sets:
                ax.clabel(contour_set, **self._clabel_kwargs)
        if self._rasterization_zorder is not None:
            ax.set_rasterization_zorder(self._rasterization_zorder)
        if hasattr(self, "_import_axis_state"):
            ax.set_xlim(move.x.place(self.xmin), move.x.place(self.xmax), auto=None)
            ax.set_ylim(move.y.place(self.ymin), move.y.place(self.ymax), auto=None)
            # Explicit edits made through the neutral setters still win.
            if self._tick_params:
                params = dict(self._tick_params)
                if "rotation" in params:
                    params["labelrotation"] = params.pop("rotation")
                ax.tick_params(**params)
            if self._legend and self._import_legends and not self._legend_kwargs:
                if ax.legend_ is not None:
                    ax.legend_.remove()
                for i, snapshot in enumerate(self._import_legends):
                    legend = snapshot.clone(ax)
                    if i < len(self._import_legends) - 1:
                        ax.add_artist(legend)
                    else:
                        ax.legend_ = legend
                        legend._remove_method = ax._remove_legend
            indicators = getattr(self, "_import_inset_indicators", {})
            for index, child in enumerate(self._import_child_axes):
                if child["kind"] == "secondary":
                    secondary = getattr(
                        ax, "secondary_" + child["orientation"] + "axis"
                    )(child["location"], functions=child["functions"])
                    secondary.set_axes_locator(child["locator"].clone(ax))
                    secondary.set(xlabel=child["xlabel"], ylabel=child["ylabel"])
                    apply_axis_state(secondary, child["state"])
                else:
                    inset = ax.inset_axes(child["bounds"])
                    inset.set_axes_locator(child["locator"].clone(ax))
                    child["subplot"].plot_matplotlib(inset, layers=layers)
                    if index in indicators:
                        ax.indicate_inset_zoom(inset, **indicators[index])

    def _symlog_transform(self, values):
        array = np.asarray(values, dtype=float)
        return np.sign(array) * np.log10(1.0 + np.abs(array))

    def _plotext_axis_scale(self, axis: str):
        return self._xaxis_scale if axis == "x" else self._yaxis_scale

    def _place(self, values, axis: str):
        """Data as drawn on an axis of a backend without a symlog scale."""
        array = np.asarray(values)
        if self._plotext_axis_scale(axis) == "symlog":
            return self._symlog_transform(array)
        return array

    def _place_x(self, values):
        return self._place(values, "x")

    def _place_y(self, values):
        return self._place(values, "y")

    def _place_scalar_x(self, value):
        return float(self._place_x([value])[0])

    def _place_scalar_y(self, value):
        return float(self._place_y([value])[0])

    # The same for settings and patches, which are not moved yet

    def _plotext_axis_transform(self, values, axis: str):
        return self._place(getattr(self._move, axis).place(np.asarray(values)), axis)

    def _transform_x(self, values):
        return self._plotext_axis_transform(values, "x")

    def _transform_y(self, values):
        return self._plotext_axis_transform(values, "y")

    def _transform_scalar_x(self, value):
        return float(self._transform_x([value])[0])

    def _transform_scalar_y(self, value):
        return float(self._transform_y([value])[0])

    def _axis_ends(self, axis):
        """The limits set for the two ends of an axis, ``None`` for an end without one.

        ``set_xlim`` and ``set_ylim`` go before ``axis()``, as in Matplotlib.
        """
        settings = self._axis_settings
        ends = [None, None]
        args = settings.get("args", ())
        if args and not isinstance(args[0], (str, bool)):
            xmin, xmax, ymin, ymax = args[0]
            ends = [xmin, xmax] if axis == "x" else [ymin, ymax]
        for index, name in enumerate((f"{axis}min", f"{axis}max")):
            for value in (settings.get(name), getattr(self, f"_{name}")):
                if value is not None:
                    ends[index] = value
        return ends

    def _plotly_base(self, axis, base, values):
        """Where bars or stems start; on a log axis, a base of 0 or less moves below the values.

        Matplotlib draws them from the lower end of such an axis, Plotly not at all.
        """
        base = np.asarray(base)
        if self._plotext_axis_scale(axis) != "log" or (base > 0).all():
            return base[()]
        ends = [end for end in self._axis_ends(axis) if end is not None]
        seen = np.concatenate([np.ravel(values).astype(float), np.ravel(ends)])
        seen = seen[seen > 0]
        lowest = seen.min() / 10 if seen.size else 1
        # A missing value stays a gap
        return np.where((base > 0) | np.isnan(base), base, lowest)[()]

    def _plotly_histogram(self, histogram, kwargs):
        """The traces of ``hist``, one per dataset."""
        horizontal = histogram.is_horizontal
        value_axis, count_axis = ("y", "x") if horizontal else ("x", "y")
        ticks = self._plotly_box_ticks[value_axis]
        ticks.extend(tick for tick in histogram.names() if tick not in ticks)
        labels = kwargs.get("label")
        labels = [] if labels is None else np.atleast_1d(np.asarray(labels, str))

        def places(values):
            if histogram.is_dated:
                return histogram.dates(values)
            return self._place(values, value_axis)

        def common(index):
            label = labels[index] if index < len(labels) else ""
            return dict(
                name=label,
                showlegend=bool(label) and bool(self._legend),
                opacity=kwargs.get("alpha"),
            )

        def bars(index, dataset):
            left, right, low, high = histogram.bars(dataset)
            both = np.concatenate([left, right])
            left, right = (
                self._plotly_base(value_axis, end, both) for end in (left, right)
            )
            base = None  # the end of the axis when it is a log axis
            if (low != 0).any():
                low = self._plotly_base(count_axis, low, high)
                if self._plotext_axis_scale(count_axis) == "log":
                    high = np.maximum(high, low)  # an empty bin
                base = self._place(low, count_axis)
            heights = self._place(high, count_axis) - (0 if base is None else base)
            # Without an edge, Plotly's template would draw thin lines between the bars
            marker = {
                "line": dict(width=0),
                **bar_style(dataset_style(kwargs, index), 1),
            }
            if histogram.is_dated:
                centers = places((left + right) / 2)
                widths = histogram.milliseconds(right - left)
            else:
                left, right = places(left), places(right)
                centers, widths = (left + right) / 2, right - left
            return go.Bar(
                **{value_axis: centers, count_axis: heights},
                base=base,
                width=widths,
                # Else the bars would stand beside those of other plots as a group
                offset=-widths / 2,
                orientation="h" if horizontal else "v",
                marker=marker,
                **common(index),
            )

        def outline(index, dataset):
            values, counts = histogram.outline(dataset)
            values = self._plotly_base(value_axis, values, values)
            counts = self._plotly_base(count_axis, counts, counts)
            style = dataset_style(kwargs, index)
            fill = kwargs.get("fill")
            if fill is None:
                fill = kwargs.get("histtype") == "stepfilled"
            if fill:
                style["facecolor"] = style.get("facecolor", style.get("color"))
                face, line = area_style({**style, "color": None})
            else:
                style["color"] = style.get("edgecolor", style.get("color"))
                face, line = None, line_style({"linewidth": 1, **style})
            return go.Scatter(
                **{
                    value_axis: places(values),
                    count_axis: self._place(counts, count_axis),
                },
                mode="lines",
                fill="toself" if fill else None,
                fillcolor=face,
                line=line,
                **common(index),
            )

        datasets = list(enumerate(histogram.datasets))
        if histogram.has_bars:
            return [bars(index, each) for index, each in datasets]
        # Matplotlib draws the outline of the first dataset on top
        return [outline(index, each) for index, each in reversed(datasets)]

    def _plotly_areas(self, line):
        """The traces of ``fill_between``, ``fill_betweenx`` or ``fill``."""
        kwargs = line["kwargs"]
        label = kwargs.get("label")
        if line["plot_type"] == "fill":
            areas, alpha = [], kwargs.get("alpha")
            has_color = any(kwargs.get(name) is not None for name in _FACE_COLORS)
            for x, y, color in polygons(line):
                style = kwargs if has_color else {**kwargs, "facecolor": color}
                areas.append((x, y, area_style(style)))
        else:
            regions, alpha = regions_between(line), kwargs.get("alpha", 0.3)
            styles = [area_style(kwargs, index) for index in range(len(regions))]
            if all(style == styles[0] for style in styles) and regions:
                # One trace, as Plotly would give each one a color of its own
                regions, styles = [joined(regions)], styles[:1]
            areas = [(*r, style) for r, style in zip(regions, styles, strict=True)]

        def place(values, axis):
            if not isinstance(values, np.ndarray):  # dates or names
                return values
            return self._place(self._plotly_base(axis, values, values), axis)

        return [
            go.Scatter(
                x=place(x, "x"),
                y=place(y, "y"),
                mode="lines",
                fill="toself",
                fillcolor=face,
                line=outline,
                opacity=alpha,
                name=label or "",
                legendgroup=label or None,
                showlegend=bool(label) and bool(self._legend) and index == 0,
            )
            for index, (x, y, (face, outline)) in enumerate(areas)
        ]

    def _own_plotly_limits(self, axis, limits=(None, None), inverted=False):
        """The values at the left and right (bottom and top) end of a Plotly axis.

        ``limits`` and ``inverted`` are the state the settings of this subplot act on: that
        of the subplots drawn before it on a shared axis. Returns the values, ``None``
        for an end Plotly finds from the data, and whether the axis was inverted, which only
        an axis with such an end needs to know.
        """
        transform = getattr(self, f"_transform_scalar_{axis}")
        limits = [
            old if new is None else transform(new)
            for old, new in zip(limits, self._axis_ends(axis), strict=True)
        ]
        if getattr(self, f"_invert_{axis}axis"):
            limits.reverse()
            inverted = not inverted
        return limits, inverted

    def _plotly_limits(self, axis):
        """The limits of a Plotly axis, also those set by subplots that share it."""
        if axis in self._plotly_shared_limits:
            return self._plotly_shared_limits[axis]
        return self._own_plotly_limits(axis)

    def _is_plotly_inverted(self, axis):
        """Whether the values of a Plotly axis grow to the left or downwards."""
        (first, last), inverted = self._plotly_limits(axis)
        if first is not None and last is not None:
            return first > last
        return inverted

    def _plotly_error_lengths(self, line, axis):
        """The :class:`ErrorBars` along ``axis`` with their lengths as drawn."""
        bars = error_bars(line, axis)
        if self._plotext_axis_scale(axis) == "symlog":
            values = np.asarray(line[axis], dtype=float)
            here = self._place(values, axis)
            bars.lower = here - self._place(values - bars.lower, axis)
            bars.upper = self._place(values + bars.upper, axis) - here
        return bars

    @staticmethod
    def _plotly_error_spec(bars, style):
        sides = dict(array=bars.upper)
        if not bars.is_symmetric:
            sides.update(arrayminus=bars.lower, symmetric=False)
        return dict(type="data", visible=True, **sides, **style)

    @staticmethod
    def _refuse_plotly_errors(line, axis):
        """Plotly leaves out error bars along dates and names without a word."""
        units = Units([line[axis]])
        if units.are_dates or units.are_names:
            raise NotImplementedError(
                f"Plotly cannot draw {axis}err between dates or names; use the "
                "matplotlib backend, or pass allow_unsupported=True to skip the "
                "plot for Plotly"
            )

    def _plotly_bar_errors(self, line, places, lengths, across, along):
        """``error_x`` and ``error_y`` of ``bar`` or ``barh``."""
        kwargs = line["kwargs"]
        options = canonical_line_kwargs(kwargs.get("error_kw") or {})
        if any(name in options for names in LIMITS.values() for name in names):
            raise NotImplementedError(
                "Plotly cannot draw limits on the error bars of a bar plot; use "
                "errorbar, the matplotlib backend, or pass allow_unsupported=True to "
                "skip the plot for Plotly"
            )
        for name in ("ecolor", "capsize"):
            if kwargs.get(name) is not None:
                options.setdefault(name, kwargs[name])
        base = kwargs.get("left" if along == "x" else "bottom")
        ends = lengths if base is None else np.asarray(base, dtype=float) + lengths
        entry = {across: places, along: ends, "kwargs": options}
        errors = {}
        for axis in ("x", "y"):
            if kwargs.get(f"{axis}err") is None:
                continue
            entry[f"{axis}err"] = kwargs[f"{axis}err"]
            self._refuse_plotly_errors(entry, axis)
            errors[f"error_{axis}"] = self._plotly_error_spec(
                self._plotly_error_lengths(entry, axis), error_style(options, "black")
            )
        return errors

    def _plotly_bars(self, line, index):
        """The traces of ``bar`` or ``barh``; ``index`` is the number of the first one."""
        kwargs = line["kwargs"]
        is_upright = line["plot_type"] == "bar"
        across, along = ("x", "y") if is_upright else ("y", "x")
        lengths = np.atleast_1d(line["height" if is_upright else "width"])
        places = np.atleast_1d(line[across])
        count = max(places.size, lengths.size)
        places, lengths = (np.broadcast_to(v, count) for v in (places, lengths))
        base = kwargs.get("bottom" if is_upright else "left")
        if base is not None:
            base = np.asarray(base, dtype=float)
            self._plotly_barmode_hint = "overlay"

        errors = self._plotly_bar_errors(line, places, lengths, across, along)
        if self._plotext_axis_scale(along) == "symlog":
            start = np.zeros(count) if base is None else base
            ends = self._place(start + lengths, along)
            if base is not None:
                base = self._place(base, along)
            lengths = ends - self._place(start, along)

        align = kwargs.get("align", "center")
        if align not in ("center", "edge"):
            raise ValueError(f"align must be 'center' or 'edge', got {align!r}")
        thickness = bar_thickness(line)
        offset = None  # else Plotly could not put bars side by side as a group
        if align == "edge":
            offset = np.minimum(thickness, 0)
        elif kwargs.get("height" if not is_upright else "width") is None:
            thickness = None

        tick_labels = kwargs.get("tick_label")
        placed = self._place(places, across)
        if tick_labels is not None:
            if placed.dtype.kind == "M":
                placed = placed.astype("datetime64[ms]")
            tick_labels = np.broadcast_to(tick_labels, count).tolist()
            self._plotly_box_ticks[across] = list(
                zip(placed.tolist(), tick_labels, strict=True)
            )

        label = kwargs.get("label", "")
        names = None
        if label is not None and not isinstance(label, str) and np.iterable(label):
            names, label = [str(name) for name in label], ""
            if len(names) != count:
                raise ValueError(f"{len(names)} labels for {count} bars")
            if kwargs.get("color") is None and kwargs.get("facecolor") is None:
                # Plotly's next color has no name, which the legend would need
                kwargs = {**kwargs, "color": f"C{index}"}
        marker = bar_style(kwargs, count)
        group = f"bars{index}" if names else None
        traces = [
            go.Bar(
                **{across: placed, along: lengths},
                base=base,
                width=None if thickness is None else np.abs(thickness),
                offset=offset,
                orientation="v" if is_upright else "h",
                name=label,
                legendgroup=group,
                showlegend=bool(label) and bool(self._legend),
                marker=marker,
                opacity=kwargs.get("alpha"),
                offsetgroup=kwargs.get("offsetgroup"),
                **errors,
            )
        ]
        if names and self._legend:
            for number, name in enumerate(names):
                if not name or name.startswith("_"):  # not in Matplotlib's legend
                    continue
                traces.append(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        marker=dict(
                            symbol="square", size=10, **one_bar_style(marker, number)
                        ),
                        opacity=kwargs.get("alpha"),
                        name=name,
                        legendgroup=group,
                        showlegend=True,
                    )
                )
        return traces

    def _plotly_errorbar(self, line, index):
        """The traces of ``errorbar``; ``index`` is the number of the first one.

        Matplotlib ends the bar of a limit with an arrow head: a trace of its own.
        """
        kwargs = line["kwargs"]
        bars = {}
        for axis in ("x", "y"):
            if line.get(f"{axis}err") is None:
                continue
            self._refuse_plotly_errors(line, axis)
            bars[axis] = self._plotly_error_lengths(line, axis)
        has_arrows = any(
            bar.lower_arrows.any() or bar.upper_arrows.any() for bar in bars.values()
        )
        label = kwargs.get("label")
        bars_only = draws_bars_only(kwargs)
        if (has_arrows or bars_only) and kwargs.get("color") is None:
            # Plotly's next color has no name, which the other traces would need
            kwargs = {**kwargs, "color": f"C{index}"}
        style = error_style(kwargs, kwargs.get("color"))
        ecolor, capsize = style["color"], style["width"]
        if capsize is None and has_arrows:
            style["width"] = 0  # Plotly's own caps would hide the arrow heads

        places = dict(x=self._place_x(line["x"]), y=self._place_y(line["y"]))
        in_legend = bool(label) and bool(self._legend)
        traces = [
            go.Scatter(
                **places,
                mode="none" if bars_only else line_mode(kwargs),
                name=label or "",
                legendgroup=(label or None) if has_arrows or bars_only else None,
                showlegend=in_legend and not bars_only,
                line=line_style(kwargs),
                marker=None if bars_only else line_marker(kwargs),
                opacity=kwargs.get("alpha"),
                **{
                    f"error_{axis}": self._plotly_error_spec(bar, style)
                    for axis, bar in bars.items()
                },
            )
        ]
        if bars_only and in_legend:  # where Plotly shows lines and markers only
            symbol = "line-ns-open" if "y" in bars else "line-ew-open"
            traces.append(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker=dict(symbol=symbol, color=ecolor, size=10),
                    name=label,
                    legendgroup=label,
                    showlegend=True,
                )
            )
        for axis, bar in bars.items():
            symbols = ["triangle-left", "triangle-right"]
            if axis == "y":
                symbols = ["triangle-down", "triangle-up"]
            if self._is_plotly_inverted(axis):
                symbols.reverse()
            for symbol, shown, side in (
                (symbols[0], bar.lower_arrows, -bar.lower),
                (symbols[1], bar.upper_arrows, bar.upper),
            ):
                if not shown.any():
                    continue
                # One place per point, as ``hover`` has one text per point
                ends = places[axis].astype(float) + side
                ends = {axis: np.where(shown, ends, np.nan)}
                traces.append(
                    go.Scatter(
                        **{**places, **ends},
                        mode="markers",
                        marker=dict(
                            symbol=symbol,
                            color=ecolor,
                            size=2 * capsize if capsize else 6,  # as Matplotlib
                        ),
                        opacity=kwargs.get("alpha"),
                        legendgroup=label or None,
                        showlegend=False,
                    )
                )
        return traces

    def _axis_mode(self):
        """The mode set by ``axis()``, such as ``"equal"``, or ``None``."""
        mode = next(iter(self._axis_settings.get("args", ())), None)
        return mode if isinstance(mode, (str, bool)) else None

    def _is_axis_hidden(self):
        return self._axis_off or self._axis_mode() in ("off", False)

    def _plotly_axline(self, line, index):
        """The place of an ``axline`` as a Plotly shape, ``None`` if it cannot be drawn.

        The ends of a sloped line depend on the ranges of the axes, which only the canvas
        knows: the line is kept in ``_plotly_axlines`` under ``index``, on the scale of the
        screen, and the canvas fills in the ends.
        """
        xy1, xy2, slope = line["xy1"], line["xy2"], line["slope"]
        if (xy2 is None) == (slope is None):
            raise TypeError("Exactly one of 'xy2' and 'slope' must be given")
        logs = [self._plotext_axis_scale(axis) == "log" for axis in ("x", "y")]
        if slope is not None:
            if {self._xaxis_scale, self._yaxis_scale} - {None, "linear"}:
                raise TypeError("'slope' cannot be used with non-linear scales")
            if slope == 0:  # x can be a date here
                y = self._place_scalar_y(xy1[1])
                return dict(x0=0, x1=1, xref="x domain", y0=y, y1=y)

        points = [
            [self._place_scalar_x(x), self._place_scalar_y(y)]
            for x, y in ([xy1] if xy2 is None else [xy1, xy2])
        ]
        for point in points:
            if any(log and value <= 0 for log, value in zip(logs, point, strict=True)):
                warnings.warn(
                    f"an axline is left out: its point {tuple(point)} is not on a log axis",
                    stacklevel=2,
                )
                return None
        screen = [
            [np.log10(value) if log else value for log, value in zip(logs, point)]
            for point in points
        ]
        if xy2 is not None:
            dx, dy = np.subtract(screen[1], screen[0])
            if dx == dy == 0:
                raise ValueError("Cannot draw a line through two identical points")
            slope = dy / dx if dx else np.inf
        x, y = points[0]
        if slope == 0:
            return dict(x0=0, x1=1, xref="x domain", y0=y, y1=y)
        if np.isinf(slope):
            return dict(x0=x, x1=x, y0=0, y1=1, yref="y domain")
        self._plotly_axlines[index] = (*screen[0], slope)
        return {}

    def _plotly_domain_values(self, axis, fractions):
        """Return the data values at fractions of an axis with explicit limits.

        ``None`` without both limits: only Plotly knows the range then.
        """
        (first, last), _ = self._plotly_limits(axis)
        if first is None or last is None:
            return None
        if self._plotext_axis_scale(axis) == "log":
            if first <= 0 or last <= 0:
                return None
            return [first * (last / first) ** fraction for fraction in fractions]
        return [first + (last - first) * fraction for fraction in fractions]

    def _plotly_shape_corners(self, shape):
        """Return the polygon outline of a rectangular shape, if hoverable.

        Spans (``axvspan``, for instance) are placed by fractions of the
        subplot on one axis; they can only be given a hover overlay when that
        axis has explicit limits.
        """
        if shape.get("type") != "rect":
            return None
        sides = {}
        try:
            for axis in ("x", "y"):
                sides[axis] = [float(shape[f"{axis}0"]), float(shape[f"{axis}1"])]
                if shape.get(f"{axis}ref") == f"{axis} domain":
                    sides[axis] = self._plotly_domain_values(axis, sides[axis])
                if sides[axis] is None:
                    return None
        except (KeyError, TypeError, ValueError):
            return None
        (x0, x1), (y0, y1) = sides["x"], sides["y"]
        return [x0, x1, x1, x0], [y0, y0, y1, y1]

    def _apply_plotly_neutral(
        self,
        line,
        traces,
        shapes,
        trace_start,
        shape_start,
        skip_shapes=(),
    ):
        """Apply the backend-neutral ``hover=`` / ``meta=`` options.

        Every trace and shape produced by ``line`` is tagged, so callers never
        have to match traces by creation order after the figure is built.
        ``hover`` may be a single string, one entry per point, or a 2-D array
        for heatmap-like traces; shapes, which cannot show hover text of their
        own, get an invisible overlay trace instead.
        """
        hover = line.get("hover")
        meta = line.get("meta")
        if hover is None and meta is None:
            return

        for trace in traces[trace_start:]:
            if meta is not None:
                try:
                    trace.update(meta=meta)
                except (ValueError, TypeError):
                    pass
            if hover is not None:
                try:
                    trace.update(hovertext=hover, hoverinfo="text")
                except (ValueError, TypeError):
                    pass

        for index in range(shape_start, len(shapes)):
            shape = shapes[index]
            if meta is not None and "name" not in shape:
                shape["name"] = str(meta)
            if hover is None or index in skip_shapes:
                continue
            corners = self._plotly_shape_corners(shape)
            if corners is None:
                continue
            x_points, y_points = corners
            traces.append(
                go.Scatter(
                    x=list(x_points) + [x_points[0]],
                    y=list(y_points) + [y_points[0]],
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(0,0,0,0)",
                    line=dict(width=0),
                    hoveron="fills",
                    hoverinfo="text",
                    hovertext=hover,
                    meta=meta,
                    showlegend=False,
                )
            )

    def _iter_layer_lines(self, layers=None):
        """The entries of the layers with their data as drawn."""
        move = self._move
        for layer_name in sorted(self.layered_line_data):
            layer_lines = self.layered_line_data[layer_name]
            if layers is not None and layer_name not in layers:
                continue
            for line in layer_lines:
                yield move.line(line)

    def plot_plotly(self, layers=None, allow_unsupported=False, fontsize=10):
        if hasattr(self, "_import_projection"):
            raise NotImplementedError(
                "Imported projections require the Matplotlib backend or fallback='raster'"
            )
        """
        Plot all lines using Plotly.

        Returns a tuple of (traces, shapes, annotations) where:
        - traces are plotly graph objects to add with fig.add_trace()
        - shapes are layout shape dicts to add with fig.add_shape()
        - annotations are layout annotation dicts to add with fig.add_annotation()
        """
        traces: list[go.BaseTraceType] = []
        shapes: list[dict] = []
        annotations: list[dict] = []
        last_heatmap_idx: int | None = None
        stackplot_count = 0
        hist_axes = None
        # Set to "overlay" while building traces whenever a bar-like trace
        # positions itself with an explicit base (stacked bars, Gantt rows,
        # flame frames); Plotly's default "group" barmode would re-offset
        # those bars and undo the positioning the caller asked for.
        self._plotly_barmode_hint = None
        # Positions and labels of the boxes on each axis, which name its ticks
        # unless the user has set them.
        self._plotly_box_ticks = {"x": [], "y": []}
        # Sloped ``axline``: its index in the shapes, and a point and the slope as drawn.
        self._plotly_axlines = {}
        # Whether the last image runs from right to left and from top to bottom.
        self._plotly_image_inverted = {"x": None, "y": None}
        # Plotly shapes (unlike traces) don't participate in axis autorange,
        # so patches would otherwise be clipped or invisible unless the caller
        # sets explicit axis limits. Track each patch's bounding box here and
        # add one invisible marker trace at the end so autorange sees them.
        patch_bounds_x: list[float] = []
        patch_bounds_y: list[float] = []
        # Indices of shapes that already got their own hover overlay trace and
        # must not receive a second one from the generic ``hover=`` handling.
        hover_handled_shapes: set[int] = set()

        # These primitives have no faithful 2-D Plotly equivalent in the
        # current backend.  Keep the default strict so a mixed plot cannot
        # silently lose data, while allowing callers to deliberately render
        # the Plotly-compatible portions of a canvas.
        unsupported_plot_types = {"matplotlib_artist"}

        def tx(values):
            return self._place_x(values)

        def ty(values):
            return self._place_y(values)

        def txs(value):
            return self._place_scalar_x(value)

        def tys(value):
            return self._place_scalar_y(value)

        def image_place(kwargs, shape):
            """The first pixel and the steps of an image, which sets the direction of the axes."""
            left, right, bottom, top = image_extent(kwargs, shape)
            self._plotly_image_inverted = {"x": left > right, "y": bottom > top}
            if kwargs.get("origin", "upper") == "upper":
                bottom, top = top, bottom  # the first row
            dx, dy = (right - left) / shape[1], (top - bottom) / shape[0]
            return dict(x0=left + dx / 2, y0=bottom + dy / 2, dx=dx, dy=dy)

        def color_scale(kwargs):
            """Colormap, limits and colorbar of a heatmap-like trace."""
            return dict(
                colorscale=_colormap_to_plotly_colorscale(kwargs.get("cmap")),
                zmin=kwargs.get("vmin"),
                zmax=kwargs.get("vmax"),
                showscale=kwargs.get("colorbar", True),
            )

        for line in self._iter_layer_lines(layers=layers):
            plot_type = line["plot_type"]
            if plot_type in ("contour", "contourf", "pcolormesh") and (
                np.ndim(line["x"]) == 2 or np.ndim(line["y"]) == 2
            ):
                if allow_unsupported:
                    continue
                raise NotImplementedError(
                    f"Plotly cannot draw {plot_type} on 2-D (curvilinear) "
                    "coordinates; use the matplotlib backend, or pass "
                    "allow_unsupported=True to skip it for Plotly"
                )
            if plot_type in unsupported_plot_types:
                if allow_unsupported:
                    continue
                raise NotImplementedError(
                    f"{plot_type} is currently supported only by the matplotlib "
                    "backend; pass allow_unsupported=True to skip it for Plotly"
                )
            if plot_type in ("plot", "scatter", "step", "errorbar"):
                try:
                    plotly_symbol(line["kwargs"].get("marker"))
                except NotImplementedError:
                    if allow_unsupported:
                        continue
                    raise
            trace_start = len(traces)
            shape_start = len(shapes)
            if plot_type == "plot":
                kwargs = line["kwargs"]
                trace = go.Scatter(
                    x=tx(line["x"]),
                    y=ty(line["y"]),
                    mode=line_mode(kwargs),
                    name=kwargs.get("label", ""),
                    showlegend=bool(kwargs.get("label")) and bool(self._legend),
                    line=line_style(kwargs),
                    marker=line_marker(kwargs),
                    opacity=kwargs.get("alpha"),
                )
                traces.append(trace)
            elif plot_type == "scatter":
                kwargs = line["kwargs"]
                # ``c`` is Matplotlib's value-per-point coloring; a plain
                # ``color`` still wins if both are given, matching ax.scatter.
                c_values = kwargs.get("c")
                mapped = None
                if c_values is not None and kwargs.get("norm") is not None:
                    from matplotlib.cm import ScalarMappable

                    mapper = ScalarMappable(
                        norm=kwargs["norm"], cmap=kwargs.get("cmap", "viridis")
                    )
                    rgba = mapper.to_rgba(np.ma.asarray(c_values))
                    mapped = dict(color=plotly_color(rgba))
                elif (
                    c_values is not None
                    and kwargs.get("color") is None
                    and np.ndim(c_values) == 1
                    and np.issubdtype(np.asarray(c_values).dtype, np.number)
                ):
                    mapped = dict(
                        color=np.asarray(c_values, dtype=float).tolist(),
                        colorscale=_colormap_to_plotly_colorscale(
                            kwargs.get("cmap", "viridis")
                        ),
                        cmin=kwargs.get("vmin", None),
                        cmax=kwargs.get("vmax", None),
                    )
                has_scale = mapped is not None and "colorscale" in mapped
                marker = kwargs.get("marker")
                size = kwargs.get("s")
                if size is not None:
                    size = np.sqrt(np.asarray(size)) * (96 / 72)
                marker_dict = dict(
                    **points_style(kwargs, np.size(line["x"]), mapped),
                    showscale=has_scale and bool(kwargs.get("colorbar", False)),
                    size=marker_size(marker, size),
                    opacity=kwargs.get("alpha", None),
                )
                trace = go.Scatter(
                    x=tx(line["x"]),
                    y=ty(line["y"]),
                    mode="none" if draws_no_line(marker) else "markers",
                    name=kwargs.get("label", ""),
                    showlegend=bool(kwargs.get("label")) and bool(self._legend),
                    marker=marker_dict,
                )
                traces.append(trace)
                if has_scale:
                    last_heatmap_idx = len(traces) - 1
            elif plot_type in ("bar", "barh"):
                try:
                    traces.extend(self._plotly_bars(line, len(traces)))
                except NotImplementedError:
                    if not allow_unsupported:
                        raise
            elif plot_type == "hist":
                # Plotly would choose other bins, so it only draws the bars
                if hist_axes is None:
                    hist_axes = Figure().subplots()
                kwargs = line["kwargs"]
                histogram = Histogram(hist_axes, line["x"], line["bins"], kwargs)
                axis = "y" if histogram.is_horizontal else "x"
                if histogram.is_named and any(
                    other["plot_type"] != "hist"
                    and np.asarray(other.get(axis)).dtype.kind == "U"
                    for other in self._iter_layer_lines(layers=layers)
                ):
                    # Plotly would put the bars, which stand at numbers, behind the names
                    if allow_unsupported:
                        continue
                    raise NotImplementedError(
                        "Plotly cannot draw a histogram of names beside another plot "
                        "with names on the same axis; use the matplotlib backend, or "
                        "pass allow_unsupported=True to skip the histogram for Plotly"
                    )
                traces.extend(self._plotly_histogram(histogram, kwargs))
            elif plot_type == "step":
                kwargs = line["kwargs"]
                where = kwargs.get("where", "pre")
                if where not in _PLOTLY_STEP_SHAPES:
                    raise ValueError(
                        f"where must be one of {sorted(_PLOTLY_STEP_SHAPES)}, "
                        f"got {where!r}"
                    )
                traces.append(
                    go.Scatter(
                        x=tx(line["x"]),
                        y=ty(line["y"]),
                        mode=line_mode(kwargs),
                        line=dict(
                            shape=_PLOTLY_STEP_SHAPES[where],
                            **line_style(kwargs),
                        ),
                        marker=line_marker(kwargs),
                        opacity=kwargs.get("alpha"),
                        name=kwargs.get("label", ""),
                        showlegend=bool(kwargs.get("label")) and bool(self._legend),
                    )
                )
            elif plot_type == "stairs":
                kwargs = line["kwargs"]
                horizontal = is_horizontal(kwargs)
                values = np.asarray(line["values"], dtype=float)
                edges = line["edges"]
                if edges is None:
                    edges = np.arange(values.size + 1)
                baseline = line["baseline"]
                if baseline is not None:
                    baseline = self._plotly_base(
                        "x" if horizontal else "y", baseline, values
                    )
                places, heights = stairs_outline(values, edges, baseline)
                if horizontal:
                    places, heights = heights, places
                fill = kwargs.get("fill", False)
                if fill:
                    # Matplotlib uses the color for the inside only, without an outline
                    style = {"linewidth": 0, **kwargs, "color": None}
                    if style.get("facecolor") is None:
                        style["facecolor"] = kwargs.get("color")
                    face, outline = area_style(style)
                else:
                    edge = kwargs.get("edgecolor")
                    edge = kwargs.get("color") if edge is None else edge
                    face, outline = None, line_style({**kwargs, "color": edge})
                traces.append(
                    go.Scatter(
                        x=tx(places),
                        y=ty(heights),
                        mode="lines",
                        fill="toself" if fill else None,
                        fillcolor=face,
                        line=outline,
                        opacity=kwargs.get("alpha"),
                        name=kwargs.get("label", ""),
                        showlegend=bool(kwargs.get("label")) and bool(self._legend),
                    )
                )
            elif plot_type == "broken_barh":
                kwargs = line["kwargs"]
                for index, (start, width) in enumerate(line["xranges"]):
                    face, outline = area_style(kwargs, index)
                    outline.pop("dash", None)  # Plotly's bars have none
                    traces.append(
                        go.Bar(
                            x=[width],
                            y=[line["yrange"][0] + line["yrange"][1] / 2],
                            base=[txs(start)],
                            orientation="h",
                            width=line["yrange"][1],
                            # Else the ranges would stand side by side as a group
                            offset=-line["yrange"][1] / 2,
                            marker=dict(color=face, line=outline),
                            opacity=kwargs.get("alpha"),
                            showlegend=False,
                        )
                    )
            elif plot_type == "pie":
                kwargs = line["kwargs"]
                labels = kwargs.get("labels", None)
                colors = kwargs.get("colors", None)
                explode = kwargs.get("explode", None)
                traces.append(
                    go.Pie(
                        values=line["x"],
                        labels=labels,
                        name=kwargs.get("label", ""),
                        showlegend=bool(self._legend),
                        marker=(
                            dict(colors=[plotly_color(c) for c in colors])
                            if colors is not None
                            else None
                        ),
                        pull=list(explode) if explode is not None else None,
                        textinfo=("percent" if kwargs.get("autopct") else None),
                    )
                )
            elif plot_type == "stem":
                kwargs = dict(line["kwargs"])
                horizontal = is_horizontal(kwargs)
                locations, heads = np.asarray(line["x"]), np.asarray(line["y"])
                if not locations.size:
                    continue
                base = kwargs.pop("bottom", 0)
                base = self._plotly_base("x" if horizontal else "y", base, heads)
                across, along = (ty, tx) if horizontal else (tx, ty)
                locations, heads = across(locations), along(heads)
                (base,) = along([base])
                label = kwargs.pop("label", None)
                heads_style, stems_style, base_style = stem_styles(kwargs)
                if isinstance(locations[0], str):  # categories, in their order
                    ends = [locations[0], locations[-1]]
                else:
                    ends = [locations.min(), locations.max()]
                stems = [
                    [value for place in locations for value in (place, place, None)],
                    [value for head in heads for value in (base, head, None)],
                ]
                # One legend entry, which hides all three parts
                has_heads = heads_style["mode"] != "none"
                for (places, lengths), style, is_named in (
                    (stems, stems_style, not has_heads),
                    ((ends, [base, base]), base_style, False),
                    ((locations, heads), heads_style, has_heads),
                ):
                    if horizontal:
                        places, lengths = lengths, places
                    traces.append(
                        go.Scatter(
                            x=places,
                            y=lengths,
                            **style,
                            name=label if is_named else None,
                            legendgroup=label,
                            showlegend=bool(is_named and label and self._legend),
                        )
                    )
            elif plot_type == "stackplot":
                kwargs = line["kwargs"]
                if kwargs.get("baseline", "zero") != "zero":
                    if allow_unsupported:
                        continue
                    raise NotImplementedError(
                        "Plotly stacks areas from baseline='zero' only; use the "
                        "matplotlib backend, or pass allow_unsupported=True to "
                        "skip the plot for Plotly"
                    )
                x_values = tx(line["x"])
                styles = {"facecolor": kwargs.get("colors"), **kwargs}
                labels = kwargs.get("labels", ())
                # Plotly adds up the traces of a group, so each one holds only
                # its own height, between the edges as they are drawn. Every
                # call has a group of its own, or it would stand on the last.
                stackplot_count += 1
                group = f"stack{stackplot_count}"
                heights = np.vstack(line["ys"]).astype(float)
                edges = np.vstack(
                    [np.zeros(heights.shape[1]), np.cumsum(heights, axis=0)]
                )
                edges = np.array([ty(edge + line.get("base", 0)) for edge in edges])
                if np.any(edges[0] != 0):  # the baseline is shifted
                    traces.append(
                        go.Scatter(
                            x=x_values,
                            y=edges[0],
                            mode="lines",
                            stackgroup=group,
                            fillcolor="rgba(0,0,0,0)",
                            line=dict(width=0),
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )
                for index, height in enumerate(np.diff(edges, axis=0)):
                    # Plotly draws the outline along the top of a layer only
                    face, outline = area_style(styles, index, color_wins=True)
                    traces.append(
                        go.Scatter(
                            x=x_values,
                            y=height,
                            mode="lines",
                            stackgroup=group,
                            fillcolor=face,
                            line=outline,
                            opacity=kwargs.get("alpha"),
                            name=labels[index] if index < len(labels) else "",
                            showlegend=bool(self._legend),
                        )
                    )
            elif plot_type == "boxplot":
                kwargs = line["kwargs"]
                horizontal = is_horizontal(kwargs)
                across, along = (ty, tx) if horizontal else (tx, ty)
                datasets = split_datasets(line["x"])
                count = len(datasets)
                positions = box_positions(kwargs, count)
                widths = kwargs.get("widths")
                if widths is None:
                    widths = box_widths(positions)
                widths = np.broadcast_to(widths, count)
                tick_labels = kwargs.get("tick_labels", kwargs.get("labels"))
                if tick_labels is None:
                    tick_labels = [f"{position:g}" for position in positions]
                elif len(tick_labels) != count:
                    raise ValueError(
                        f"{len(tick_labels)} tick labels for {count} boxes"
                    )
                tick_axis = "y" if horizontal else "x"
                if kwargs.get("manage_ticks", True):
                    self._plotly_box_ticks[tick_axis].extend(
                        zip(across(positions).tolist(), tick_labels, strict=True)
                    )
                whis = kwargs.get("whis")
                for values, position, width in zip(
                    datasets, positions, widths, strict=True
                ):
                    if not values.size:
                        continue
                    # Matplotlib's own numbers: Plotly's quartiles follow
                    # another rule, so it only gets to draw them.
                    (stats,) = boxplot_stats(values, whis=1.5 if whis is None else whis)
                    fliers = stats["fliers"] if kwargs.get("showfliers", True) else []
                    place = across(np.array([position]))
                    data = dict(
                        q1=along(np.array([stats["q1"]])),
                        median=along(np.array([stats["med"]])),
                        q3=along(np.array([stats["q3"]])),
                        lowerfence=along(np.array([stats["whislo"]])),
                        upperfence=along(np.array([stats["whishi"]])),
                    )
                    if kwargs.get("showmeans"):
                        data["mean"] = along(np.array([stats["mean"]]))
                    if len(fliers):
                        data["x" if horizontal else "y"] = [along(np.array(fliers))]
                    data["y" if horizontal else "x"] = place
                    traces.append(
                        go.Box(
                            **data,
                            orientation="h" if horizontal else "v",
                            width=width,
                            boxpoints="all" if len(fliers) else False,
                            jitter=0,
                            pointpos=0,
                            boxmean=True if kwargs.get("showmeans") else None,
                            showlegend=False,
                        )
                    )
            elif plot_type == "violinplot":
                from matplotlib.mlab import GaussianKDE

                kwargs = line["kwargs"]
                horizontal = is_horizontal(kwargs)
                across, along = (ty, tx) if horizontal else (tx, ty)
                datasets = split_datasets(line["dataset"])
                positions = box_positions(kwargs, len(datasets))
                widths = np.broadcast_to(kwargs.get("widths", 0.5), len(datasets))
                for values, position, width in zip(
                    datasets, positions, widths, strict=True
                ):
                    if not values.size:
                        continue
                    values = along(values)
                    bandwidth = None
                    if np.ptp(values) > 0:
                        kernel = GaussianKDE(values, kwargs.get("bw_method"))
                        bandwidth = float(kernel.factor * np.std(values, ddof=1))
                    places = across(np.full(values.shape, position))
                    traces.append(
                        go.Violin(
                            x=values if horizontal else places,
                            y=places if horizontal else values,
                            orientation="h" if horizontal else "v",
                            width=width,
                            bandwidth=bandwidth,
                            spanmode="hard",
                            points=False,
                            showlegend=False,
                        )
                    )
            elif plot_type == "eventplot":
                # Matplotlib resolves the rows, offsets, lengths and styles
                for row in (
                    Figure().subplots().eventplot(line["positions"], **line["kwargs"])
                ):
                    segments = row.get_segments()
                    if not len(segments):
                        continue
                    style = dict(
                        color=plotly_color(row.get_colors()[0]),
                        width=float(row.get_linewidth()),
                        dash=plotly_dash(row.get_linestyle()[0]),
                    )
                    for (x0, y0), (x1, y1) in segments:
                        shapes.append(
                            dict(
                                type="line",
                                x0=txs(x0),
                                x1=txs(x1),
                                y0=tys(y0),
                                y1=tys(y1),
                                line=style,
                            )
                        )
            elif plot_type == "contour":
                kwargs = line["kwargs"]
                contours = dict(coloring="lines")
                if self._clabel_kwargs is not None:
                    contours["showlabels"] = True
                    contours["labelfont"] = font_style(self._clabel_kwargs, fontsize)
                traces.append(
                    go.Contour(
                        x=line["x"],
                        y=line["y"],
                        z=line["z"],
                        contours=contours,
                        colorscale=_colormap_to_plotly_colorscale(
                            kwargs.get("cmap", "viridis")
                        ),
                        showscale=kwargs.get("colorbar", True),
                        zmin=kwargs.get("vmin"),
                        zmax=kwargs.get("vmax"),
                    )
                )
                last_heatmap_idx = len(traces) - 1
            elif plot_type == "contourf":
                kwargs = line["kwargs"]
                contours = {}
                if self._clabel_kwargs is not None:
                    contours["showlabels"] = True
                    contours["labelfont"] = font_style(self._clabel_kwargs, fontsize)
                traces.append(
                    go.Contour(
                        x=line["x"],
                        y=line["y"],
                        z=line["z"],
                        colorscale=_colormap_to_plotly_colorscale(
                            kwargs.get("cmap", "viridis")
                        ),
                        showscale=kwargs.get("colorbar", True),
                        contours=contours,
                        zmin=kwargs.get("vmin"),
                        zmax=kwargs.get("vmax"),
                    )
                )
                last_heatmap_idx = len(traces) - 1
            elif plot_type == "pcolormesh":
                kwargs = line["kwargs"]
                traces.append(
                    go.Heatmap(
                        x=line["x"],
                        y=line["y"],
                        z=line["z"],
                        colorscale=_colormap_to_plotly_colorscale(
                            kwargs.get("cmap", "viridis")
                        ),
                        showscale=kwargs.get("colorbar", True),
                        zmin=kwargs.get("vmin"),
                        zmax=kwargs.get("vmax"),
                    )
                )
                last_heatmap_idx = len(traces) - 1
            elif plot_type in ("pcolor", "pcolorfast"):
                # Plotly's heatmap is the closest equivalent to Matplotlib's
                # pseudocolor artists.  The cell-centered rendering differs
                # slightly from pcolor, but preserves the data and color map.
                kwargs = line["kwargs"]
                traces.append(
                    go.Heatmap(
                        x=line["x"],
                        y=line["y"],
                        z=line["z"],
                        opacity=kwargs.get("alpha", None),
                        **color_scale(kwargs),
                    )
                )
                last_heatmap_idx = len(traces) - 1
            elif plot_type == "hexbin":
                kwargs = line["kwargs"]
                gridsize = kwargs.get("gridsize", 30)
                if not np.isscalar(gridsize):
                    gridsize = 30
                traces.append(
                    go.Histogram2d(
                        x=tx(line["x"]),
                        y=ty(line["y"]),
                        nbinsx=gridsize,
                        nbinsy=gridsize,
                        **color_scale(kwargs),
                    )
                )
                last_heatmap_idx = len(traces) - 1
            elif plot_type == "matshow":
                kwargs = line["kwargs"]
                place = image_place(kwargs, np.shape(line["data"]))
                traces.append(
                    go.Heatmap(z=line["data"], **place, **color_scale(kwargs))
                )
                last_heatmap_idx = len(traces) - 1
            elif plot_type == "quiver":
                kwargs = line["kwargs"]
                x_values = np.asarray(line["x"])
                y_values = np.asarray(line["y"])
                u_values = np.asarray(line["u"])
                v_values = np.asarray(line["v"])
                if u_values.ndim == 2 and x_values.ndim == 1 and y_values.ndim == 1:
                    x_values, y_values = np.meshgrid(x_values, y_values)
                x_values, y_values, u_values, v_values = np.broadcast_arrays(
                    x_values, y_values, u_values, v_values
                )
                color = plotly_color(kwargs.get("color", "black"))
                arrow_width = kwargs.get("linewidth", kwargs.get("width", 1))
                for x_start, y_start, u_value, v_value in zip(
                    x_values.flat, y_values.flat, u_values.flat, v_values.flat
                ):
                    raw_x_start = x_start
                    raw_y_start = y_start
                    x_start = txs(raw_x_start)
                    y_start = tys(raw_y_start)
                    x_end = txs(raw_x_start + u_value)
                    y_end = tys(raw_y_start + v_value)
                    annotations.append(
                        dict(
                            x=x_end,
                            y=y_end,
                            ax=x_start,
                            ay=y_start,
                            axref="x",
                            ayref="y",
                            text="",
                            showarrow=True,
                            arrowhead=2,
                            arrowsize=kwargs.get("headlength", 1),
                            arrowwidth=arrow_width,
                            arrowcolor=color,
                            opacity=kwargs.get("alpha", 1),
                        )
                    )
            elif plot_type == "spy":
                kwargs = line["kwargs"]
                matrix = np.asarray(line["matrix"])
                traces.append(
                    go.Heatmap(
                        **image_place(kwargs, matrix.shape),
                        z=(matrix != 0).astype(int),
                        colorscale=kwargs.get(
                            "cmap", [[0, "rgba(0,0,0,0)"], [1, "black"]]
                        ),
                        showscale=False,
                        xgap=kwargs.get("markersize", 0),
                        ygap=kwargs.get("markersize", 0),
                    )
                )
            elif plot_type == "triplot":
                import matplotlib.tri as mtri

                kwargs = line["kwargs"]
                triangulation = mtri.Triangulation(
                    line["x"], line["y"], triangles=line["triangles"]
                )
                x_values = []
                y_values = []
                x_data = np.asarray(line["x"])
                y_data = np.asarray(line["y"])
                for triangle in triangulation.triangles:
                    indices = [*triangle, triangle[0]]
                    x_values.extend(x_data[indices].tolist() + [None])
                    y_values.extend(y_data[indices].tolist() + [None])
                transformed_x = [
                    None if value is None else txs(value) for value in x_values
                ]
                transformed_y = [
                    None if value is None else tys(value) for value in y_values
                ]
                traces.append(
                    go.Scatter(
                        x=transformed_x,
                        y=transformed_y,
                        mode="lines",
                        line=dict(
                            color=plotly_color(kwargs.get("color", None)),
                            dash=plotly_dash(
                                kwargs.get("linestyle"), kwargs.get("linewidth")
                            ),
                            width=kwargs.get("linewidth", None),
                        ),
                        name=kwargs.get("label", ""),
                        showlegend=bool(kwargs.get("label")) and bool(self._legend),
                    )
                )
            elif plot_type == "tripcolor":
                import matplotlib.tri as mtri
                from plotly.colors import sample_colorscale

                kwargs = line["kwargs"]
                triangulation = mtri.Triangulation(
                    line["x"], line["y"], triangles=line["triangles"]
                )
                x_data = np.asarray(line["x"])
                y_data = np.asarray(line["y"])
                c_data = np.asarray(line["c"])
                if c_data.ndim == 0:
                    c_data = np.full(len(x_data), c_data.item())
                triangle_values = (
                    c_data
                    if c_data.size == len(triangulation.triangles)
                    else np.asarray(
                        [
                            np.mean(c_data[triangle])
                            for triangle in triangulation.triangles
                        ]
                    )
                )
                finite_values = triangle_values[np.isfinite(triangle_values)]
                minimum, maximum = kwargs.get("vmin"), kwargs.get("vmax")
                if minimum is None:
                    minimum = finite_values.min() if finite_values.size else 0.0
                if maximum is None:
                    maximum = finite_values.max() if finite_values.size else 1.0
                scale = maximum - minimum or 1.0
                colorscale = _colormap_to_plotly_colorscale(kwargs.get("cmap"))
                edge_color = plotly_color(kwargs.get("edgecolors", "black"))
                for triangle, value in zip(
                    triangulation.triangles, triangle_values, strict=False
                ):
                    if not np.isfinite(value):  # masked, as in Matplotlib
                        continue
                    fraction = float(np.clip((value - minimum) / scale, 0, 1))
                    fill_color = sample_colorscale(colorscale, [fraction])[0]
                    indices = [*triangle, triangle[0]]
                    traces.append(
                        go.Scatter(
                            x=tx(x_data[indices]),
                            y=ty(y_data[indices]),
                            mode="lines",
                            fill="toself",
                            fillcolor=fill_color,
                            line=dict(color=edge_color),
                            showlegend=False,
                        )
                    )
                # The filled triangles have no color scale: a colorbar needs a
                # trace that has one and shows nothing.
                traces.append(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        marker=dict(
                            color=[float(minimum)],
                            colorscale=colorscale,
                            cmin=float(minimum),
                            cmax=float(maximum),
                            showscale=bool(kwargs.get("colorbar", False)),
                        ),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
                last_heatmap_idx = len(traces) - 1
            elif plot_type == "streamplot":
                import matplotlib.pyplot as mpl_plt

                kwargs = dict(line["kwargs"])
                stream_figure, stream_axis = mpl_plt.subplots()
                try:
                    stream_set = stream_axis.streamplot(
                        line["x"], line["y"], line["u"], line["v"], **kwargs
                    )
                    segments = stream_set.lines.get_segments()
                    colors = stream_set.lines.get_colors()
                    widths = stream_set.lines.get_linewidths()
                    for index, segment in enumerate(segments):
                        if len(segment) < 2:
                            continue
                        color = plotly_color(colors[min(index, len(colors) - 1)])
                        width = widths[min(index, len(widths) - 1)]
                        traces.append(
                            go.Scatter(
                                x=tx(segment[:, 0]),
                                y=ty(segment[:, 1]),
                                mode="lines",
                                line=dict(color=color, width=width),
                                showlegend=False,
                            )
                        )
                finally:
                    mpl_plt.close(stream_figure)
            elif plot_type in ("tricontour", "tricontourf"):
                import matplotlib.pyplot as mpl_plt
                import matplotlib.tri as mtri

                kwargs = dict(line["kwargs"])
                kwargs.pop("colorbar", None)
                kwargs.pop("label", None)
                triangulation = mtri.Triangulation(
                    line["x"], line["y"], triangles=line["triangles"]
                )
                contour_figure, contour_axis = mpl_plt.subplots()
                try:
                    if plot_type == "tricontourf":
                        contour_set = contour_axis.tricontourf(
                            triangulation, line["z"], **kwargs
                        )
                        colors = contour_set.get_facecolors()
                    else:
                        contour_set = contour_axis.tricontour(
                            triangulation, line["z"], **kwargs
                        )
                        colors = contour_set.get_edgecolors()
                    for index, path in enumerate(contour_set.get_paths()):
                        vertices = path.vertices
                        if len(vertices) < 2:
                            continue
                        color = plotly_color(colors[min(index, len(colors) - 1)])
                        traces.append(
                            go.Scatter(
                                x=tx(vertices[:, 0]),
                                y=ty(vertices[:, 1]),
                                mode="lines",
                                fill="toself" if plot_type == "tricontourf" else None,
                                fillcolor=color if plot_type == "tricontourf" else None,
                                line=dict(color=color),
                                showlegend=False,
                            )
                        )
                finally:
                    mpl_plt.close(contour_figure)
            elif plot_type == "table":
                kwargs = line["kwargs"]
                cell_text = line["cellText"] or []
                col_labels = kwargs.get("colLabels")
                row_labels = kwargs.get("rowLabels")
                if col_labels is not None:
                    header_values = list(col_labels)
                    rows = cell_text
                elif cell_text:
                    header_values = []
                    rows = cell_text
                else:
                    header_values = []
                    rows = []
                columns = list(map(list, zip(*rows))) if rows else []
                if row_labels is not None:
                    columns.insert(0, list(row_labels))
                    if header_values:
                        header_values.insert(0, "")
                traces.append(
                    go.Table(
                        header=dict(values=header_values),
                        cells=dict(values=columns),
                    )
                )
            elif plot_type == "gantt":
                kwargs = line["kwargs"]
                tasks = line["tasks"]
                start_times = tx(line["start_times"])
                durations = np.asarray(line["durations"])
                y_positions = list(range(len(tasks)))
                self._plotly_barmode_hint = "overlay"
                trace = go.Bar(
                    x=durations,
                    y=y_positions,
                    base=start_times,
                    width=kwargs.get("height", None),
                    orientation="h",
                    name=kwargs.get("label", ""),
                    showlegend=bool(kwargs.get("label")) and bool(self._legend),
                    marker=bar_style(kwargs, len(tasks)),
                    opacity=kwargs.get("alpha", None),
                )
                traces.append(trace)
            elif plot_type == "flame_chart":
                kwargs = line["kwargs"]
                labels = line["labels"]
                parents = line["parents"]
                values = np.asarray(line["values"])
                start_times = line["start_times"]

                # Calculate depths
                n = len(labels)
                depths = np.zeros(n, dtype=int)
                if start_times is None:
                    start_times = np.zeros(n)
                else:
                    start_times = tx(start_times)

                for i in range(n):
                    if parents[i] is None:
                        depths[i] = 0
                    else:
                        parent_idx = (
                            parents[i]
                            if isinstance(parents[i], int)
                            else list(labels).index(parents[i])
                        )
                        depths[i] = depths[parent_idx] + 1

                # Frames are drawn as a single horizontal bar trace rather
                # than layout shapes, so they carry hover text, per-frame
                # colors, legend entries and zoom/click behaviour.
                frame_colors = [
                    plotly_color(color)
                    for color in _flame_frame_colors(kwargs, depths, n, css=True)
                ]
                hover = line.get("hover")
                if hover is None:
                    hover = [
                        f"{label}<br>{float(value):g}"
                        for label, value in zip(labels, values, strict=False)
                    ]
                self._plotly_barmode_hint = "overlay"
                traces.append(
                    go.Bar(
                        x=[float(value) for value in values],
                        y=[float(depth) + 0.45 for depth in depths],
                        base=[float(start) for start in start_times],
                        width=0.9,
                        orientation="h",
                        name=kwargs.get("label", "") or "",
                        showlegend=bool(kwargs.get("label")) and bool(self._legend),
                        marker=dict(
                            color=frame_colors,
                            line=dict(
                                color=plotly_color(kwargs.get("edgecolor", "black")),
                                width=kwargs.get("linewidth", 0.5),
                            ),
                        ),
                        opacity=kwargs.get("alpha", None),
                        customdata=list(labels),
                        hovertext=hover,
                        hoverinfo="text",
                    )
                )

                is_wide = _wide_frames(start_times, values)
                for i in range(n):
                    # Add text annotation if the frame is wide enough
                    if is_wide[i]:
                        annotations.append(
                            dict(
                                x=float(start_times[i] + values[i] / 2),
                                y=float(depths[i] + 0.45),
                                text=labels[i],
                                showarrow=False,
                                font=dict(size=8, color="white"),
                            )
                        )
            elif plot_type in ("fill_between", "fill_betweenx", "fill"):
                try:
                    traces.extend(self._plotly_areas(line))
                except NotImplementedError:
                    if not allow_unsupported:
                        raise
            elif plot_type == "errorbar":
                try:
                    traces.extend(self._plotly_errorbar(line, len(traces)))
                except NotImplementedError:
                    if not allow_unsupported:
                        raise
            elif plot_type in ("axhline", "axvline", "hlines", "vlines"):
                kwargs = line["kwargs"]
                if plot_type in ("hlines", "vlines"):
                    names = (
                        ("y", "xmin", "xmax")
                        if plot_type == "hlines"
                        else ("x", "ymin", "ymax")
                    )
                    positions = np.atleast_1d(line[names[0]])
                    starts, ends = (
                        np.broadcast_to(line[name], positions.shape)
                        for name in names[1:]
                    )
                else:
                    positions = [None]
                # Matplotlib's plural names give one value per line and repeat
                count = len(positions)
                colors = per_item(
                    kwargs.get("color", kwargs.get("colors", "black")),
                    count,
                    is_one_color,
                )
                linestyles = per_item(
                    kwargs.get("linestyle", kwargs.get("linestyles")),
                    count,
                    is_one_linestyle,
                )
                widths = per_item(
                    kwargs.get("linewidth", kwargs.get("linewidths", 1)),
                    count,
                    np.isscalar,
                )
                styles = [
                    dict(
                        color=plotly_color(color),
                        dash=plotly_dash(linestyle, width),
                        width=width,
                    )
                    for color, linestyle, width in zip(
                        colors, linestyles, widths, strict=True
                    )
                ]
                # Layout shapes never appear in a Plotly legend, unlike their
                # Matplotlib equivalents; add a zero-data dummy trace so a
                # labeled line still shows up.
                if kwargs.get("label") and self._legend and styles:
                    traces.append(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="lines",
                            name=kwargs["label"],
                            line=styles[0],
                            showlegend=True,
                        )
                    )
                if plot_type == "axhline":
                    shapes.append(
                        dict(
                            type="line",
                            x0=kwargs.get("xmin", 0),
                            x1=kwargs.get("xmax", 1),
                            xref="x domain",
                            y0=tys(line["y"]),
                            y1=tys(line["y"]),
                            line=styles[0],
                        )
                    )
                elif plot_type == "axvline":
                    shapes.append(
                        dict(
                            type="line",
                            y0=kwargs.get("ymin", 0),
                            y1=kwargs.get("ymax", 1),
                            yref="y domain",
                            x0=txs(line["x"]),
                            x1=txs(line["x"]),
                            line=styles[0],
                        )
                    )
                elif plot_type == "hlines":
                    for y, xmin, xmax, style in zip(
                        positions, starts, ends, styles, strict=True
                    ):
                        shapes.append(
                            dict(
                                type="line",
                                x0=txs(xmin),
                                x1=txs(xmax),
                                y0=tys(y),
                                y1=tys(y),
                                line=style,
                            )
                        )
                elif plot_type == "vlines":
                    for x, ymin, ymax, style in zip(
                        positions, starts, ends, styles, strict=True
                    ):
                        shapes.append(
                            dict(
                                type="line",
                                x0=txs(x),
                                x1=txs(x),
                                y0=tys(ymin),
                                y1=tys(ymax),
                                line=style,
                            )
                        )
            elif plot_type in ("axvspan", "axhspan"):
                kwargs = line["kwargs"]
                face, outline = area_style(kwargs, color_wins=True)
                span_shape = dict(
                    type="rect",
                    fillcolor=face,
                    opacity=kwargs.get("alpha", 0.3),
                    line=outline,
                )
                if plot_type == "axvspan":
                    span_shape.update(
                        x0=txs(line["xmin"]),
                        x1=txs(line["xmax"]),
                        y0=kwargs.get("ymin", 0),
                        y1=kwargs.get("ymax", 1),
                        yref="y domain",
                    )
                else:
                    span_shape.update(
                        x0=kwargs.get("xmin", 0),
                        x1=kwargs.get("xmax", 1),
                        xref="x domain",
                        y0=tys(line["ymin"]),
                        y1=tys(line["ymax"]),
                    )
                shapes.append(span_shape)
                if kwargs.get("label") and self._legend:
                    traces.append(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="markers",
                            name=kwargs["label"],
                            marker=dict(
                                color=face,
                                opacity=kwargs.get("alpha", 0.3),
                                symbol="square",
                                size=12,
                            ),
                            showlegend=True,
                        )
                    )
            elif plot_type == "arrow":
                kwargs = line["kwargs"]
                annotations.append(
                    dict(
                        x=txs(line["x"] + line["dx"]),
                        y=tys(line["y"] + line["dy"]),
                        ax=txs(line["x"]),
                        ay=tys(line["y"]),
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        text="",
                        showarrow=True,
                        arrowhead=kwargs.get("arrowhead", 2),
                        **arrow_style(kwargs),
                    )
                )
            elif plot_type == "axline":
                kwargs = line["kwargs"]
                shape = self._plotly_axline(line, len(shapes))
                if shape is not None:
                    style = line_style(kwargs, "black")
                    shapes.append(dict(type="line", line=style, **shape))
                    if kwargs.get("label") and self._legend:  # as for axhline
                        traces.append(
                            go.Scatter(
                                x=[None],
                                y=[None],
                                mode="lines",
                                name=kwargs["label"],
                                line=style,
                                showlegend=True,
                            )
                        )
            elif plot_type in ("text", "annotate"):
                kwargs = line["kwargs"]
                # Matplotlib's ha/va anchor the text block to the (x, y)
                # point; Plotly's xanchor/yanchor do the same thing under a
                # different name ("center" means the same in both).
                ha_to_xanchor = {"left": "left", "right": "right", "center": "center"}
                va_to_yanchor = {
                    "top": "top",
                    "bottom": "bottom",
                    "center": "middle",
                    "center_baseline": "middle",
                    "baseline": "bottom",
                }
                font = font_style(kwargs, fontsize)
                ha = kwargs.get("ha", kwargs.get("horizontalalignment"))
                va = kwargs.get("va", kwargs.get("verticalalignment"))
                anchors = dict(
                    xanchor=ha_to_xanchor.get(ha, "left"),
                    yanchor=va_to_yanchor.get(va, "bottom"),
                )
                if plot_type == "text":
                    transform = kwargs.get("transform", "data")
                    if transform == "data":
                        x = txs(float(line["x"]))
                        y = tys(float(line["y"]))
                        refs = {}
                    elif transform in ("axes", "figure"):
                        # fractions of the subplot or of the whole figure
                        x, y = float(line["x"]), float(line["y"])
                        ref = "domain" if transform == "axes" else "paper"
                        refs = {"xref": f"x {ref}", "yref": f"y {ref}"}
                        if transform == "figure":
                            refs = {"xref": "paper", "yref": "paper"}
                    else:
                        raise NotImplementedError(
                            "Plotly places text in 'data', 'axes' or 'figure' "
                            f"coordinates, not {transform!r}"
                        )
                    text = line["s"]
                    annotations.append(
                        dict(
                            x=x,
                            y=y,
                            text=text,
                            showarrow=False,
                            **anchors,
                            font=font,
                            **refs,
                        )
                    )
                else:
                    coords = kwargs.get("xycoords", "data")
                    textcoords = kwargs.get("textcoords") or coords
                    offset = textcoords in ("offset points", "offset pixels")
                    if coords != "data" or not (offset or textcoords == "data"):
                        raise NotImplementedError(
                            "Plotly places annotations in 'data' coordinates and their "
                            "text there or at an offset in points or pixels, not "
                            f"xycoords={coords!r} with textcoords={textcoords!r}"
                        )
                    x = txs(float(line["xy"][0]))
                    y = tys(float(line["xy"][1]))
                    ann = dict(x=x, y=y, text=line["text"], font=font, **anchors)
                    xytext = line["xytext"]
                    # As in Matplotlib: an arrow only when asked for, else the text at xytext
                    arrowprops = kwargs.get("arrowprops")
                    ann["showarrow"] = arrowprops is not None
                    if ann["showarrow"]:
                        size = font.get("size", fontsize)
                        ann.update(_plotly_arrow(arrowprops, size))
                        ann["arrowcolor"] = plotly_color(ann["arrowcolor"])
                    if offset:
                        # From the point, as Matplotlib takes xy for a missing xytext
                        dx, dy = map(float, line["xy"] if xytext is None else xytext)
                        if ann["showarrow"]:
                            ann.update(ax=dx, ay=-dy)
                        else:
                            ann.update(xshift=dx, yshift=dy)
                    else:
                        if xytext is not None:
                            x, y = txs(float(xytext[0])), tys(float(xytext[1]))
                        if ann["showarrow"]:
                            ann.update(axref="x", ayref="y", ax=x, ay=y)
                        else:
                            ann.update(x=x, y=y)
                    annotations.append(ann)
            elif plot_type == "imshow":
                kwargs = line["kwargs"]
                data = np.ma.asarray(line["data"])
                place = image_place(kwargs, data.shape)
                if data.ndim == 3 or kwargs.get("norm") is not None:
                    from matplotlib.cm import ScalarMappable

                    mapper = ScalarMappable(
                        norm=kwargs.get("norm"), cmap=kwargs.get("cmap", "viridis")
                    )
                    rgba = mapper.to_rgba(data)
                    if kwargs.get("alpha") is not None:
                        rgba[..., 3] *= np.asarray(kwargs["alpha"])
                    pixels = np.asarray(rgba, dtype=float).copy()
                    pixels[..., :3] *= 255
                    trace = go.Image(
                        z=pixels,
                        colormodel="rgba",
                        **place,
                        visible=kwargs.get("visible", True),
                    )
                else:
                    trace = go.Heatmap(
                        z=data.astype(float).filled(np.nan),
                        **place,
                        colorscale=_colormap_to_plotly_colorscale(
                            kwargs.get("cmap", "viridis")
                        ),
                        zmin=kwargs.get("vmin"),
                        zmax=kwargs.get("vmax"),
                        showscale=kwargs.get("colorbar", False),
                        opacity=kwargs.get("alpha"),
                        visible=kwargs.get("visible", True),
                    )
                traces.append(trace)
                last_heatmap_idx = (
                    len(traces) - 1 if isinstance(trace, go.Heatmap) else None
                )
            elif plot_type == "colorbar":
                if last_heatmap_idx is not None:
                    trace = traces[last_heatmap_idx]
                    # Value-colored scatter markers carry their own scale.
                    target = trace.marker if trace.type == "scatter" else trace
                    target.update(showscale=True)
                    label = line.get("label", "") or line["kwargs"].get("label", "")
                    if label:
                        target.update(colorbar=dict(title=dict(text=label)))
            elif plot_type == "patch":
                kwargs = line["kwargs"]
                patch = line["patch"]
                outline = _patch_outline(patch)
                if outline is None:
                    if allow_unsupported:
                        continue
                    raise NotImplementedError(
                        f"Plotly cannot draw a {type(patch).__name__}; use the "
                        "matplotlib backend, or pass allow_unsupported=True to skip "
                        "it for Plotly"
                    )
                if not len(outline):
                    continue
                x_points = self._transform_x(outline[:, 0]).tolist()
                y_points = self._transform_y(outline[:, 1]).tolist()

                def _patch_line_color():
                    return plotly_color(
                        kwargs.get(
                            "edgecolor",
                            kwargs.get(
                                "color",
                                (
                                    patch.get_edgecolor()
                                    if hasattr(patch, "get_edgecolor")
                                    else "black"
                                ),
                            ),
                        )
                    )

                def _patch_fill_color():
                    return plotly_color(
                        kwargs.get(
                            "facecolor",
                            (
                                patch.get_facecolor()
                                if hasattr(patch, "get_facecolor")
                                else None
                            ),
                        )
                    )

                patch_label = kwargs.get("label")
                if patch_label is None and hasattr(patch, "get_label"):
                    raw = patch.get_label()
                    if raw and not str(raw).startswith("_"):
                        patch_label = str(raw)

                hovertext = line.get("hover")
                if hovertext is None:
                    hovertext = kwargs.get("hovertext")

                if _is_upright_rectangle(patch):
                    (x0, x1), (y0, y1) = x_points[:2], y_points[1:3]
                    place = dict(type="rect", x0=x0, y0=y0, x1=x1, y1=y1)
                else:
                    points = zip(x_points, y_points, strict=True)
                    path = "M " + " L ".join(f"{x},{y}" for x, y in points) + " Z"
                    place = dict(type="path", path=path)
                shapes.append(
                    dict(
                        **place,
                        line=dict(color=_patch_line_color()),
                        fillcolor=_patch_fill_color(),
                        opacity=kwargs.get("alpha", None),
                    )
                )
                patch_bounds_x.extend(x_points)
                patch_bounds_y.extend(y_points)
                if hovertext is not None:
                    # Plotly shapes can't show hover info themselves, so an
                    # invisible filled polygon trace is overlaid on top of
                    # the shape's outline to make the whole area hoverable.
                    hover_handled_shapes.add(len(shapes) - 1)
                    traces.append(
                        go.Scatter(
                            x=x_points + x_points[:1],
                            y=y_points + y_points[:1],
                            mode="lines",
                            fill="toself",
                            fillcolor="rgba(0,0,0,0)",
                            line=dict(width=0),
                            hoveron="fills",
                            hoverinfo="text",
                            hovertext=hovertext,
                            showlegend=False,
                        )
                    )

                # Plotly shapes don't participate in legends; add a dummy trace.
                if patch_label and bool(self._legend):
                    traces.append(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="lines",
                            name=patch_label,
                            line=dict(color=_patch_line_color()),
                            showlegend=True,
                        )
                    )

            self._apply_plotly_neutral(
                line,
                traces,
                shapes,
                trace_start,
                shape_start,
                skip_shapes=hover_handled_shapes,
            )

        if patch_bounds_x:
            traces.append(
                go.Scatter(
                    x=patch_bounds_x,
                    y=patch_bounds_y,
                    mode="markers",
                    marker=dict(opacity=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        if self._bar_label_kwargs is not None:
            label_kwargs = self._bar_label_kwargs
            fmt = label_kwargs.get("fmt", "%g")

            def place(transform, value):  # a number, or the name of a category
                return np.asarray(transform([value])).tolist()[0]

            def format_bar_label(value):
                if callable(fmt):
                    return str(fmt(value))
                if "%" in str(fmt):
                    return str(fmt) % value
                return str(fmt).format(x=value)

            padding = label_kwargs.get("padding", 0)
            # 1 when the values of an axis grow to the right or the top
            outwards = {
                axis: -1 if self._is_plotly_inverted(axis) else 1 for axis in ("x", "y")
            }

            for line in self._iter_layer_lines(layers=layers):
                if line["plot_type"] == "bar":
                    x_values = bar_centers(line)
                    heights = np.asarray(line["height"])
                    bottom = np.asarray(line["kwargs"].get("bottom", 0))
                    for x_value, height, base in zip(
                        x_values,
                        heights,
                        np.broadcast_to(bottom, heights.shape),
                        strict=False,
                    ):
                        edge = base + height
                        side = -outwards["y"] if height < 0 else outwards["y"]
                        annotations.append(
                            dict(
                                x=place(tx, x_value),
                                y=tys(edge),
                                text=format_bar_label(height),
                                showarrow=False,
                                yanchor="top" if side < 0 else "bottom",
                                yshift=side * padding,
                            )
                        )
                elif line["plot_type"] == "barh":
                    y_values = bar_centers(line)
                    widths = np.asarray(line["width"])
                    left = np.asarray(line["kwargs"].get("left", 0))
                    for y_value, width, start in zip(
                        y_values,
                        widths,
                        np.broadcast_to(left, widths.shape),
                        strict=False,
                    ):
                        edge = start + width
                        side = -outwards["x"] if width < 0 else outwards["x"]
                        annotations.append(
                            dict(
                                x=txs(edge),
                                y=place(ty, y_value),
                                text=format_bar_label(width),
                                showarrow=False,
                                xanchor="right" if side < 0 else "left",
                                xshift=side * padding,
                            )
                        )

        return traces, shapes, annotations

    def _symlog_inverse(self, values):
        array = np.asarray(values, dtype=float)
        return np.sign(array) * (10 ** np.abs(array) - 1.0)

    def _plotext_plot_kwargs(self, kwargs):
        return {
            key: kwargs[key]
            for key in ("marker", "color", "label")
            if kwargs.get(key) is not None
        }

    def _plotext_scatter_kwargs(self, kwargs):
        filtered = self._plotext_plot_kwargs(kwargs)
        if kwargs.get("style") is not None:
            filtered["style"] = kwargs["style"]
        return filtered

    def _plotext_bar_kwargs(self, kwargs):
        return {
            key: kwargs[key]
            for key in ("marker", "color", "fill", "width", "label")
            if kwargs.get(key) is not None
        }

    def _plotext_text_kwargs(self, kwargs):
        return {
            key: kwargs[key]
            for key in ("color", "background", "style", "orientation", "alignment")
            if kwargs.get(key) is not None
        }

    def _plotext_native(self, value):
        return value.item() if isinstance(value, np.generic) else value

    def _plotext_color(self, *candidates):
        for color in candidates:
            if color is None:
                continue
            if isinstance(color, tuple) and len(color) >= 4 and color[3] == 0:
                continue
            return color
        return None

    def _plotext_patch_style(self, patch, kwargs):
        edgecolor = kwargs.get(
            "edgecolor",
            kwargs.get(
                "color",
                patch.get_edgecolor() if hasattr(patch, "get_edgecolor") else None,
            ),
        )
        facecolor = kwargs.get(
            "facecolor",
            patch.get_facecolor() if hasattr(patch, "get_facecolor") else None,
        )
        fill = kwargs.get("fill")
        if fill is None and hasattr(patch, "get_fill"):
            fill = bool(patch.get_fill())
        fill = bool(fill)
        color = self._plotext_color(facecolor if fill else None, edgecolor, facecolor)
        label = kwargs.get("label")
        if label is None and hasattr(patch, "get_label"):
            patch_label = patch.get_label()
            if patch_label and not str(patch_label).startswith("_"):
                label = patch_label
        return color, fill, label

    def _plotext_patch_vertices(self, patch):
        if hasattr(patch, "get_path") and hasattr(patch, "get_patch_transform"):
            vertices = np.asarray(
                patch.get_path().transformed(patch.get_patch_transform()).vertices
            )
        elif hasattr(patch, "get_xy"):
            vertices = np.asarray(patch.get_xy())
        else:
            raise NotImplementedError(
                f"plotext backend does not support patch type: {type(patch).__name__}"
            )
        if vertices.size == 0:
            return vertices.reshape(0, 2)
        if vertices.shape[1] != 2:
            raise NotImplementedError(
                f"plotext backend does not support patch type: {type(patch).__name__}"
            )
        return vertices

    def _plotext_patch_bounds(self, patch):
        vertices = self._plotext_patch_vertices(patch)
        if vertices.size == 0:
            return [], []
        return vertices[:, 0].tolist(), vertices[:, 1].tolist()

    def _plotext_apply_patch_transform(self, vertices):
        if vertices.size == 0:
            return vertices
        transformed = np.empty_like(vertices, dtype=float)
        transformed[:, 0] = self._transform_x(vertices[:, 0])
        transformed[:, 1] = self._transform_y(vertices[:, 1])
        return transformed

    def _plotext_draw_patch(self, ax, patch, kwargs):
        color, fill, label = self._plotext_patch_style(patch, kwargs)
        vertices = self._plotext_apply_patch_transform(
            self._plotext_patch_vertices(patch)
        )
        if vertices.size == 0:
            return color
        if not np.array_equal(vertices[0], vertices[-1]):
            vertices = np.vstack([vertices, vertices[0]])
        plot_kwargs = {"color": color, "label": label}
        if fill:
            plot_kwargs["fillx"] = "internal"
        ax.plot(vertices[:, 0].tolist(), vertices[:, 1].tolist(), **plot_kwargs)
        return color

    def _coerce_numeric_array(self, values):
        if values is None:
            return None
        array = np.asarray(values)
        if array.ndim == 0:
            array = array.reshape(1)
        try:
            return array.astype(float)
        except (TypeError, ValueError):
            return None

    def _plotext_errors(self, line, axis):
        """The full width of each error bar, which Plotext draws around the point."""
        bars = error_bars(line, axis)
        return None if bars is None else bars.total.tolist()

    def _plotext_bounds(self, layers=None):
        xs = []
        ys = []

        def extend_x(values):
            array = self._coerce_numeric_array(values)
            if array is not None:
                xs.extend(array.tolist())

        def extend_y(values):
            array = self._coerce_numeric_array(values)
            if array is not None:
                ys.extend(array.tolist())

        for line in self._iter_layer_lines(layers=layers):
            plot_type = line["plot_type"]
            if plot_type in {"plot", "scatter", "errorbar"}:
                x = self._place_x(line["x"])
                y = self._place_y(line["y"])
                extend_x(x)
                extend_y(y)
                xerr = self._plotext_errors(line, "x")
                yerr = self._plotext_errors(line, "y")
                xerr = self._coerce_numeric_array(xerr)
                yerr = self._coerce_numeric_array(yerr)
                if xerr is not None:
                    extend_x(x - xerr)
                    extend_x(x + xerr)
                if yerr is not None:
                    extend_y(y - yerr)
                    extend_y(y + yerr)
            elif plot_type == "bar":
                extend_x(self._place_x(line["x"]))
                extend_y(np.asarray(line["height"]))
                extend_y([self._place_scalar_y(0)])
            elif plot_type == "fill_between":
                extend_x(self._place_x(line["x"]))
                extend_y(self._place_y(line["y1"]))
                extend_y(self._place_y(line["y2"]))
            elif plot_type == "hlines":
                extend_y(self._place_y(line["y"]))
                extend_x(self._place_x(line["xmin"]))
                extend_x(self._place_x(line["xmax"]))
            elif plot_type == "vlines":
                extend_x(self._place_x(line["x"]))
                extend_y(self._place_y(line["ymin"]))
                extend_y(self._place_y(line["ymax"]))
            elif plot_type == "axhline":
                extend_y([self._place_scalar_y(line["y"])])
            elif plot_type == "axvline":
                extend_x([self._place_scalar_x(line["x"])])
            elif plot_type == "annotate":
                extend_x([self._place_scalar_x(line["xy"][0])])
                extend_y([self._place_scalar_y(line["xy"][1])])
                if line["xytext"] is not None:
                    extend_x([self._place_scalar_x(line["xytext"][0])])
                    extend_y([self._place_scalar_y(line["xytext"][1])])
            elif plot_type == "text":
                extend_x([self._place_scalar_x(line["x"])])
                extend_y([self._place_scalar_y(line["y"])])
            elif plot_type == "imshow":
                data = np.asarray(line["data"])
                if data.ndim >= 2 and data.shape[0] and data.shape[1]:
                    extend_x([0, data.shape[1] - 1])
                    extend_y([0, data.shape[0] - 1])
            elif plot_type == "patch":
                patch_xs, patch_ys = self._plotext_patch_bounds(line["patch"])
                extend_x(self._transform_x(patch_xs))
                extend_y(self._transform_y(patch_ys))
        return xs, ys

    def _plotext_axis_limit(self, value, axis: str):
        if value is None:
            return None
        if axis == "x":
            return self._transform_scalar_x(value)
        return self._transform_scalar_y(value)

    def _plotext_ranges(self, layers=None):
        xs, ys = self._plotext_bounds(layers=layers)
        xmin = self._plotext_axis_limit(self._xmin, "x")
        if xmin is None:
            xmin = min(xs) if xs else None
        xmax = self._plotext_axis_limit(self._xmax, "x")
        if xmax is None:
            xmax = max(xs) if xs else None
        ymin = self._plotext_axis_limit(self._ymin, "y")
        if ymin is None:
            ymin = min(ys) if ys else None
        ymax = self._plotext_axis_limit(self._ymax, "y")
        if ymax is None:
            ymax = max(ys) if ys else None
        return xmin, xmax, ymin, ymax

    def _plotext_format_tick(self, value):
        value = float(value)
        if abs(value) >= 1000 or (0 < abs(value) < 0.01):
            return f"{value:.1e}"
        if value.is_integer():
            return str(int(value))
        return f"{value:.3g}"

    def _plotext_symlog_ticks(self, axis: str, lower, upper, ticks=None, labels=None):
        if ticks is not None:
            positions = self._plotext_axis_transform(ticks, axis).tolist()
            if labels is None:
                drawn = getattr(self._move, axis).place(np.asarray(ticks))
                labels = [self._plotext_format_tick(tick) for tick in drawn]
            return positions, list(labels)

        if lower is None or upper is None:
            return None, None

        positions = np.linspace(lower, upper, 5)
        labels = [
            self._plotext_format_tick(value)
            for value in self._symlog_inverse(positions)
        ]
        return positions.tolist(), labels

    def _plotext_apply_aspect(self, ax, layers=None):
        if self._aspect in (None, "auto"):
            return
        if self._aspect == "equal":
            aspect = 1.0
        elif isinstance(self._aspect, (int, float)):
            aspect = float(self._aspect)
        else:
            raise NotImplementedError(
                f"plotext backend does not support aspect={self._aspect!r}"
            )
        if aspect <= 0:
            raise ValueError("Aspect ratio must be positive.")

        xmin, xmax, ymin, ymax = self._plotext_ranges(layers=layers)
        if None in (xmin, xmax, ymin, ymax):
            return
        x_span = abs(xmax - xmin) or 1.0
        y_span = abs(ymax - ymin) or 1.0
        height = 16
        width = int(round(height * (x_span / (y_span * aspect)) * 2.0))
        title_hint = len(
            " | ".join(
                [
                    part
                    for part in [self._title, getattr(self, "_caption", None)]
                    if part
                ]
            )
        )
        width = max(40, title_hint + 6, min(width, 80))
        ax.plotsize(width, height)

    def _plotext_colorbar_note(self, image_data, label):
        data = np.asarray(image_data)
        if data.size == 0:
            return label or "colorbar"
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            return label or "colorbar"
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        prefix = f"{label}: " if label else ""
        return f"{prefix}{self._plotext_format_tick(vmin)}..{self._plotext_format_tick(vmax)}"

    def _plotext_add_legend(self, ax, entries, layers=None):
        if self._xaxis_scale in {"log", "symlog"} or self._yaxis_scale in {
            "log",
            "symlog",
        }:
            return

        unique_entries = []
        seen = set()
        for label, color in entries:
            if not label or label in seen:
                continue
            unique_entries.append((label, color))
            seen.add(label)
        if not unique_entries:
            return

        xmin, xmax, ymin, ymax = self._plotext_ranges(layers=layers)
        if None in (xmin, xmax, ymin, ymax):
            return

        x_span = xmax - xmin or 1.0
        y_span = ymax - ymin or 1.0
        x_pos = xmin + 0.7 * x_span
        y_pos = ymax - 0.08 * y_span
        y_step = 0.08 * y_span

        for index, (label, color) in enumerate(unique_entries):
            ax.text(
                label,
                x_pos,
                y_pos - index * y_step,
                color=color,
                alignment="left",
            )

    def plot_plotext(self, ax, layers=None):
        legend_entries = []
        colorbar_notes = []
        last_image_data = None
        for line in self._iter_layer_lines(layers=layers):
            plot_type = line["plot_type"]
            kwargs = line["kwargs"]
            if plot_type == "plot":
                x = self._place_x(line["x"]).tolist()
                y = self._place_y(line["y"]).tolist()
                plot_kwargs = self._plotext_plot_kwargs(kwargs)
                if draws_no_line(kwargs.get("linestyle", "solid")):
                    ax.scatter(x, y, **plot_kwargs)
                else:
                    ax.plot(x, y, **plot_kwargs)
                legend_entries.append((kwargs.get("label"), kwargs.get("color")))
            elif plot_type == "scatter":
                x = self._place_x(line["x"]).tolist()
                y = self._place_y(line["y"]).tolist()
                scatter_kwargs = self._plotext_scatter_kwargs(kwargs)
                ax.scatter(x, y, **scatter_kwargs)
                legend_entries.append((kwargs.get("label"), kwargs.get("color")))
            elif plot_type == "bar":
                transformed_heights = np.asarray(line["height"])
                bar_kwargs = self._plotext_bar_kwargs(kwargs)
                if "width" in bar_kwargs:  # a fraction of the distance of the bars
                    bar_kwargs["width"] = bar_kwargs["width"] / abs(self._xscale)
                if self._plotext_axis_scale("y") == "symlog":
                    transformed_heights = self._symlog_transform(transformed_heights)
                    bar_kwargs["minimum"] = 0.0
                ax.bar(
                    self._place_x(line["x"]).tolist(),
                    transformed_heights.tolist(),
                    **bar_kwargs,
                )
                legend_entries.append((kwargs.get("label"), kwargs.get("color")))
            elif plot_type == "gantt":
                tasks = line["tasks"]
                start_times = self._place_x(line["start_times"]).tolist()
                durations = (np.asarray(line["durations"])).tolist()
                y_positions = list(range(len(tasks)))
                gantt_kwargs = self._plotext_bar_kwargs(kwargs)
                gantt_kwargs["orientation"] = "h"
                for i, (start, duration) in enumerate(zip(start_times, durations)):
                    ax.bar(
                        [start + duration / 2],
                        [i],
                        width=duration,
                        **gantt_kwargs,
                    )
                ax.yticks(y_positions, tasks)
                legend_entries.append((kwargs.get("label"), kwargs.get("color")))
            elif plot_type == "flame_chart":
                labels = line["labels"]
                parents = line["parents"]
                values = (np.asarray(line["values"])).tolist()
                start_times = line["start_times"]

                # Calculate depths
                n = len(labels)
                depths = np.zeros(n, dtype=int)
                if start_times is None:
                    start_times = np.zeros(n).tolist()
                else:
                    start_times = self._place_x(line["start_times"]).tolist()

                for i in range(n):
                    if parents[i] is None:
                        depths[i] = 0
                    else:
                        parent_idx = (
                            parents[i]
                            if isinstance(parents[i], int)
                            else list(labels).index(parents[i])
                        )
                        depths[i] = depths[parent_idx] + 1

                # Draw bars for each frame
                flame_kwargs = self._plotext_bar_kwargs(kwargs)
                flame_kwargs["orientation"] = "h"

                # Explicit per-frame colors win; otherwise cycle by depth using
                # names the terminal backend understands.
                explicit_colors = kwargs.get("colors")
                if isinstance(explicit_colors, str) or not hasattr(
                    explicit_colors, "__len__"
                ):
                    explicit_colors = (
                        None if explicit_colors is None else [explicit_colors]
                    )
                depth_colors = ["red", "green", "blue", "yellow", "cyan", "magenta"]

                for i in range(n):
                    if explicit_colors:
                        color = explicit_colors[i % len(explicit_colors)]
                    else:
                        color = depth_colors[depths[i] % len(depth_colors)]

                    ax.bar(
                        [start_times[i] + values[i] / 2],
                        [depths[i]],
                        width=values[i],
                        color=color,
                        **{k: v for k, v in flame_kwargs.items() if k != "color"},
                    )

                legend_entries.append((kwargs.get("label"), kwargs.get("color")))
            elif plot_type == "fill_between":
                x = self._place_x(line["x"]).tolist()
                y1 = self._place_y(line["y1"]).tolist()
                plot_kwargs = self._plotext_plot_kwargs(kwargs)
                if np.isscalar(line["y2"]):
                    plot_kwargs["filly"] = line["y2"]
                    ax.plot(x, y1, **plot_kwargs)
                else:
                    y2 = self._place_y(line["y2"]).tolist()
                    polygon_x = x + x[::-1]
                    polygon_y = y1 + y2[::-1]
                    plot_kwargs["fillx"] = "internal"
                    ax.plot(polygon_x, polygon_y, **plot_kwargs)
                legend_entries.append((kwargs.get("label"), kwargs.get("color")))
            elif plot_type == "errorbar":
                x = self._place_x(line["x"]).tolist()
                y = self._place_y(line["y"]).tolist()
                ax.error(
                    x,
                    y,
                    xerr=self._plotext_errors(line, "x"),
                    yerr=self._plotext_errors(line, "y"),
                    color=kwargs.get("color"),
                    label=kwargs.get("label"),
                )
                legend_entries.append((kwargs.get("label"), kwargs.get("color")))
            elif plot_type == "hlines":
                ys = np.atleast_1d(line["y"])
                xmins = np.atleast_1d(line["xmin"])
                xmaxs = np.atleast_1d(line["xmax"])
                count = max(len(ys), len(xmins), len(xmaxs))
                ys = np.resize(ys, count)
                xmins = np.resize(xmins, count)
                xmaxs = np.resize(xmaxs, count)
                for y, xmin, xmax in zip(ys, xmins, xmaxs):
                    ax.plot(
                        self._place_x([xmin, xmax]).tolist(),
                        [self._place_scalar_y(y), self._place_scalar_y(y)],
                        color=kwargs.get("color"),
                    )
            elif plot_type == "vlines":
                xs = np.atleast_1d(line["x"])
                ymins = np.atleast_1d(line["ymin"])
                ymaxs = np.atleast_1d(line["ymax"])
                count = max(len(xs), len(ymins), len(ymaxs))
                xs = np.resize(xs, count)
                ymins = np.resize(ymins, count)
                ymaxs = np.resize(ymaxs, count)
                for x, ymin, ymax in zip(xs, ymins, ymaxs):
                    ax.plot(
                        [self._place_scalar_x(x), self._place_scalar_x(x)],
                        self._place_y([ymin, ymax]).tolist(),
                        color=kwargs.get("color"),
                    )
            elif plot_type == "annotate":
                text_x, text_y = (
                    line["xytext"] if line["xytext"] is not None else line["xy"]
                )
                arrowprops = kwargs.get("arrowprops")
                text_x = self._plotext_native(self._place_scalar_x(text_x))
                text_y = self._plotext_native(self._place_scalar_y(text_y))
                xy_x = self._plotext_native(self._place_scalar_x(line["xy"][0]))
                xy_y = self._plotext_native(self._place_scalar_y(line["xy"][1]))
                if arrowprops:
                    arrow_color = (
                        arrowprops.get("color")
                        if isinstance(arrowprops, dict)
                        else kwargs.get("color")
                    )
                    ax.plot(
                        [text_x, xy_x],
                        [text_y, xy_y],
                        color=arrow_color,
                    )
                ax.text(
                    line["text"],
                    text_x,
                    text_y,
                    **self._plotext_text_kwargs(kwargs),
                )
            elif plot_type == "text":
                ax.text(
                    line["s"],
                    self._place_scalar_x(line["x"]),
                    self._place_scalar_y(line["y"]),
                    **self._plotext_text_kwargs(kwargs),
                )
            elif plot_type == "imshow":
                if not self._move.is_identity:
                    raise NotImplementedError(
                        "plotext backend draws an image at its indices and cannot "
                        "shift or scale it"
                    )
                unsupported = set(kwargs) - {"marker", "style", "fast"}
                if unsupported:
                    unsupported_str = ", ".join(sorted(unsupported))
                    raise NotImplementedError(
                        f"plotext backend does not support imshow kwargs: {unsupported_str}"
                    )
                ax.matrix_plot(
                    np.asarray(line["data"]).tolist(),
                    marker=kwargs.get("marker"),
                    style=kwargs.get("style"),
                    fast=kwargs.get("fast", False),
                )
                last_image_data = line["data"]
            elif plot_type == "patch":
                patch_color = self._plotext_draw_patch(ax, line["patch"], kwargs)
                patch_label = kwargs.get("label")
                if patch_label is None and hasattr(line["patch"], "get_label"):
                    candidate = line["patch"].get_label()
                    if candidate and not str(candidate).startswith("_"):
                        patch_label = candidate
                legend_entries.append((patch_label, patch_color))
            elif plot_type == "colorbar":
                colorbar_notes.append(
                    self._plotext_colorbar_note(last_image_data, line.get("label"))
                )
            elif plot_type == "axhline":
                ax.horizontal_line(
                    self._place_scalar_y(line["y"]),
                    color=kwargs.get("color"),
                )
            elif plot_type == "axvline":
                ax.vertical_line(
                    self._place_scalar_x(line["x"]),
                    color=kwargs.get("color"),
                )
            else:
                raise NotImplementedError(
                    f"plotext backend does not support plot type: {plot_type}"
                )

        self._plotext_apply_aspect(ax, layers=layers)
        title_parts = [
            part for part in [self._title, getattr(self, "_caption", None)] if part
        ]
        if colorbar_notes:
            title_parts.extend(colorbar_notes)
        if title_parts:
            ax.title(" | ".join(title_parts))
        if self._xlabel:
            ax.xlabel(self._xlabel)
        if self._ylabel:
            ax.ylabel(self._ylabel)
        if self._grid:
            ax.grid(True, True)
        if self.xmin is not None or self.xmax is not None:
            ax.xlim(
                self._plotext_axis_limit(self.xmin, "x"),
                self._plotext_axis_limit(self.xmax, "x"),
            )
        if self.ymin is not None or self.ymax is not None:
            ax.ylim(
                self._plotext_axis_limit(self.ymin, "y"),
                self._plotext_axis_limit(self.ymax, "y"),
            )
        if self._xaxis_scale is not None:
            if self._xaxis_scale not in {"linear", "log", "symlog"}:
                raise NotImplementedError(
                    f"plotext backend does not support xscale={self._xaxis_scale!r}"
                )
            if self._xaxis_scale == "log":
                ax.xscale("log")
        if self._yaxis_scale is not None:
            if self._yaxis_scale not in {"linear", "log", "symlog"}:
                raise NotImplementedError(
                    f"plotext backend does not support yscale={self._yaxis_scale!r}"
                )
            if self._yaxis_scale == "log":
                ax.yscale("log")
        if self._xticks is not None:
            if self._xaxis_scale == "symlog":
                positions, labels = self._plotext_symlog_ticks(
                    "x",
                    self._plotext_axis_limit(self.xmin, "x"),
                    self._plotext_axis_limit(self.xmax, "x"),
                    ticks=self._xticks,
                    labels=self._xticklabels,
                )
                ax.xticks(positions, labels)
            else:
                ax.xticks(self._transform_x(self._xticks).tolist(), self._xticklabels)
        elif self._xaxis_scale == "symlog":
            positions, labels = self._plotext_symlog_ticks(
                "x",
                self._plotext_axis_limit(self.xmin, "x"),
                self._plotext_axis_limit(self.xmax, "x"),
            )
            if positions is not None:
                ax.xticks(positions, labels)
        if self._yticks is not None:
            if self._yaxis_scale == "symlog":
                positions, labels = self._plotext_symlog_ticks(
                    "y",
                    self._plotext_axis_limit(self.ymin, "y"),
                    self._plotext_axis_limit(self.ymax, "y"),
                    ticks=self._yticks,
                    labels=self._yticklabels,
                )
                ax.yticks(positions, labels)
            else:
                ax.yticks(self._transform_y(self._yticks).tolist(), self._yticklabels)
        elif self._yaxis_scale == "symlog":
            positions, labels = self._plotext_symlog_ticks(
                "y",
                self._plotext_axis_limit(self.ymin, "y"),
                self._plotext_axis_limit(self.ymax, "y"),
            )
            if positions is not None:
                ax.yticks(positions, labels)
        if self._legend:
            self._plotext_add_legend(ax, legend_entries, layers=layers)

    @property
    def xmin(self):
        return self._xmin

    @property
    def xmax(self):
        return self._xmax

    @property
    def ymin(self):
        return self._ymin

    @property
    def ymax(self):
        return self._ymax

    # Getter and Setter for grid
    @property
    def grid(self):
        return self._grid

    @grid.setter
    def grid(self, value):
        self._grid = value

    def legend(self, **kwargs):
        """Show the legend, as Matplotlib's ``Axes.legend``.

        ``kwargs`` are Matplotlib's (``loc``, ``fontsize``, ``ncols``, ...).
        The entries are the labelled artists of the subplot; ``set_legend``
        hides the legend again.
        """
        self.set_legend(True, **kwargs)


if __name__ == "__main__":
    plotter = LinePlot(xlabel="x", ylabel="y", title="Example", legend=True)
    plotter.plot([0, 1, 2, 3], [0, 1, 4, 9], label="Line 1")
    plotter.plot(
        [0, 1, 2, 3], [0, 2, 3, 6], linestyle="dashed", color="red", label="Line 2"
    )
    plotter.scatter([0, 1, 2, 3], [0, 0.5, 2, 5], label="Scatter")
