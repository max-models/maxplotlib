"""Matplotlib's colors, line styles, edges and markers in Plotly's words.

``None`` stands for a color nobody gave: Plotly then takes the next one of its own colors.
"""

import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np
import plotly.graph_objects as go
from matplotlib.font_manager import weight_dict
from matplotlib.markers import MarkerStyle
from matplotlib.text import Text

from maxplotlib.utils.plot_format import draws_no_line

TRANSPARENT = "rgba(0,0,0,0)"

#: Matplotlib's line styles in Plotly's words.
_DASHES = {
    "-": "solid",
    "solid": "solid",
    "--": "dash",
    "dashed": "dash",
    ":": "dot",
    "dotted": "dot",
    "-.": "dashdot",
    "dashdot": "dashdot",
}
#: Matplotlib's markers as Plotly's symbols.
SYMBOLS = {
    "o": "circle",
    ".": "circle",
    ",": "square",
    "s": "square",
    "^": "triangle-up",
    "v": "triangle-down",
    "<": "triangle-left",
    ">": "triangle-right",
    "P": "cross",
    "X": "x",
    "*": "star",
    "D": "diamond",
    "d": "diamond-tall",
    "p": "pentagon",
    "h": "hexagon",
    "H": "hexagon2",
    "8": "octagon",
}
#: The markers made of lines only, which have no inside.
LINE_SYMBOLS = {
    "x": "x-thin-open",
    "+": "cross-thin-open",
    "1": "y-down-open",
    "2": "y-up-open",
    "3": "y-left-open",
    "4": "y-right-open",
    "|": "line-ns-open",
    "_": "line-ew-open",
}


#: Matplotlib's names for each part of a font.
_FONT_NAMES = {
    "size": ("fontsize", "size"),
    "weight": ("fontweight", "weight"),
    "style": ("fontstyle", "style"),
    "family": ("fontfamily", "family", "fontname"),
}
_FONT_PROPERTIES = ("fontproperties", "font_properties", "font")


def plotly_dash(linestyle, linewidth=None):
    """Plotly's ``dash`` for a Matplotlib line style.

    A ``(offset, (on, off, ...))`` pattern is scaled by the line width, as in
    Matplotlib; Plotly has no offset. Any other style is drawn solid.
    """
    if isinstance(linestyle, str):
        return _DASHES.get(linestyle, "solid")
    if isinstance(linestyle, (tuple, list)) and len(linestyle) == 2:
        pattern = linestyle[1]
        if pattern is not None and len(pattern):
            scale = 1 if linewidth is None else float(linewidth)
            return ",".join(f"{float(length) * scale:g}px" for length in pattern)
    return "solid"


def is_one_color(color):
    """Whether this is one color, not a list with one per bar, point or line."""
    # Any string, as Plotly takes CSS colors that Matplotlib does not know
    if isinstance(color, str) or mcolors.is_color_like(color):
        return True
    return len(color) in (3, 4) and all(
        np.isscalar(part) and not isinstance(part, str) for part in color
    )


def is_one_linestyle(style):
    """Whether this is one line style, a name or ``(offset, pattern)``, not a list."""
    return isinstance(style, str) or (
        len(style) == 2 and np.isscalar(style[0]) and not isinstance(style[0], str)
    )


def per_item(values, count, is_single):
    """One value per line, bar or point: a single value for all, or a list that repeats."""
    if values is None or is_single(values):
        return [values] * count
    values = list(values)
    if not values:
        return [None] * count
    return [values[index % len(values)] for index in range(count)]


def plotly_color(value):
    """A color, or a list of them, as Plotly reads it; names of CSS stay as they are."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 2 and isinstance(value[0], str) and np.isreal(value[1]):
            return plotly_color(mcolors.to_rgba(*value))  # (color, alpha)
        if len(value) and not is_one_color(value):
            return [plotly_color(color) for color in value]
        arr = np.asarray(value).astype(float).reshape(-1)
        if arr.size in (3, 4):
            rgb = (arr[:3] * 255.0) if np.all(arr[:3] <= 1.0) else arr[:3]
            r, g, b = [int(round(float(x))) for x in rgb]
            if arr.size == 4:
                a = float(arr[3])
                if a > 1.0:
                    a = a / 255.0
                return f"rgba({r},{g},{b},{a})"
            return f"rgb({r},{g},{b})"
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "none":
            return TRANSPARENT
        if lowered.startswith(("#", "rgb", "hsl", "hwb", "lab", "lch", "ok")):
            return value
        # Matplotlib color spellings Plotly does not accept, such as
        # "tab:blue", "C0" or the single-letter shorthands. CSS named
        # colors are passed through unchanged.
        if lowered in mcolors.CSS4_COLORS:
            return value
        try:
            return mcolors.to_hex(value, keep_alpha=False)
        except ValueError:
            return value
    return value


def _given(kwargs, *names):
    """The first of these values that is set."""
    return next((kwargs[name] for name in names if kwargs.get(name) is not None), None)


def _is_none(color):
    return isinstance(color, str) and color.strip().lower() == "none"


def _colors(values, count):
    """One Plotly color, or a list with one per bar or point."""
    if values is None or is_one_color(values):
        return plotly_color(values)
    return [plotly_color(color) for color in per_item(values, count, is_one_color)]


def _widths(values, count):
    if values is None:
        return 1  # Matplotlib's
    return values if np.isscalar(values) else per_item(values, count, np.isscalar)


def _own_marker(marker):
    """The name in a ``MarkerStyle`` that changes nothing else, or the marker as it is."""
    if (
        isinstance(marker, MarkerStyle)
        and marker.get_fillstyle() == MarkerStyle(marker.get_marker()).get_fillstyle()
        and marker.get_user_transform() is None
    ):
        return marker.get_marker()
    return marker


def plotly_symbol(marker):
    """Plotly's symbol for a marker of Matplotlib; Plotly's own names stay as they are.

    Raises ``NotImplementedError`` for a marker Plotly does not have.
    """
    marker = _own_marker(marker)
    if marker is None:
        return "circle"
    if isinstance(marker, str):
        if draws_no_line(marker):
            return "circle"  # not drawn
        symbol = SYMBOLS.get(marker) or LINE_SYMBOLS.get(marker, marker)
        try:
            return go.scatter.Marker(symbol=symbol).symbol
        except ValueError:
            pass
    raise NotImplementedError(
        f"Plotly has no marker {marker!r}; use another one or the matplotlib backend, "
        "or pass allow_unsupported=True to skip the plot for Plotly"
    )


def marker_size(marker, size):
    """The size of a marker: a point is a circle of half the size."""
    if _own_marker(marker) == ".":
        return np.multiply(6 if size is None else size, 0.5)[()]  # 6 is Plotly's
    return size


def _opened(symbol):
    return symbol if symbol.endswith("-open") else f"{symbol}-open"


def line_style(kwargs, default_color=None):
    """Color, dash and width of a line."""
    width = kwargs.get("linewidth")
    return dict(
        color=plotly_color(kwargs.get("color", default_color)),
        dash=plotly_dash(kwargs.get("linestyle"), width),
        width=width,
    )


def area_style(kwargs, index=0, *, color_wins=False):
    """The fill color and the outline of the area with this number.

    In Matplotlib ``color`` is for both, and either gives way to the name of its own part or
    (``color_wins``) not. Without an edge color the area has no outline, whatever its line
    width. A list has one value per area.
    """

    def pick(is_single, *names):
        return per_item(_given(kwargs, *names), index + 1, is_single)[index]

    names = ("color",), ("facecolor", "facecolors"), ("edgecolor", "edgecolors")
    color, face, edge = (pick(is_one_color, *group) for group in names)
    if color is not None:
        face = color if color_wins or face is None else face
        edge = color if color_wins or edge is None else edge
    if isinstance(edge, str) and edge == "face":
        edge = face
    linestyle = pick(is_one_linestyle, "linestyle", "linestyles")
    width = pick(np.isscalar, "linewidth", "linewidths")
    if edge is None or _is_none(edge) or draws_no_line(linestyle):
        return plotly_color(face), dict(width=0)
    width = 1 if width is None else width
    return plotly_color(face), dict(
        color=plotly_color(edge), dash=plotly_dash(linestyle, width), width=width
    )


def _is_filled(kwargs):
    fill = kwargs.get("fill")
    return fill is None or bool(fill)


def error_style(kwargs, color):
    """Color and widths of error bars; ``color`` is theirs without ``ecolor``."""
    ecolor = _given(kwargs, "ecolor")
    capsize = kwargs.get("capsize")
    return dict(
        color=plotly_color(color if ecolor is None else ecolor),
        thickness=_given(kwargs, "elinewidth", "linewidth", "capthick"),
        # Without ``capsize``, Matplotlib draws no caps and Plotly its own
        width=None if capsize is None else float(capsize),
    )


def bar_style(kwargs, count):
    """The marker of a bar trace. ``color`` is for the inside; Plotly's bars have no dashes."""
    marker = dict(color=_colors(_given(kwargs, "facecolor", "color"), count))
    edge = _given(kwargs, "edgecolor", "edgecolors")
    if not _is_filled(kwargs):
        marker["color"] = TRANSPARENT
        edge = "black" if edge is None else edge
    if edge is not None:  # else Matplotlib draws no edge, whatever its width
        width = _given(kwargs, "linewidth", "linewidths")
        marker["line"] = dict(color=_colors(edge, count), width=_widths(width, count))
    return marker


def one_bar_style(marker, index):
    """The part of the marker of a bar trace that is for the bar with this number."""
    return {
        name: one_bar_style(value, index)
        if isinstance(value, dict)
        else value[index]
        if isinstance(value, list)
        else value
        for name, value in marker.items()
    }


def dataset_style(kwargs, index):
    """The colors and edges of one dataset of a histogram; a list has one value for each."""
    style = {}
    for names, is_single in (
        (("color",), is_one_color),
        (("facecolor", "facecolors"), is_one_color),
        (("edgecolor", "edgecolors"), is_one_color),
        (("linestyle", "linestyles"), is_one_linestyle),
        (("linewidth", "linewidths"), np.isscalar),
    ):
        value = _given(kwargs, *names)
        if value is not None:
            style[names[0]] = per_item(value, index + 1, is_single)[index]
    return style


def points_style(kwargs, count, mapped=None):
    """Symbol, color and outline of the points of a scatter plot.

    ``mapped`` holds the values and the color scale of points colored by a value.
    """
    symbol = plotly_symbol(kwargs.get("marker"))
    face = _given(kwargs, "facecolor", "facecolors", "color")
    if kwargs.get("c") is not None and kwargs.get("color") is None:
        face = kwargs["c"]
    edge = _given(kwargs, "edgecolor", "edgecolors", "color")
    width = _given(kwargs, "linewidth", "linewidths")

    if symbol in LINE_SYMBOLS.values():
        color = mapped or dict(color=_colors(face, count))
        width = 1.5 if width is None else _widths(width, count)
        return dict(symbol=symbol, **color, line=dict(width=width))
    if mapped is None and _is_none(face):
        # The outline of an open symbol has the color of the marker
        if edge is None or (isinstance(edge, str) and edge == "face"):
            edge = "none"
        style = dict(symbol=_opened(symbol), color=_colors(edge, count))
        if width is not None:
            style["line"] = dict(width=_widths(width, count))
        return style

    style = dict(symbol=symbol, **(mapped or dict(color=_colors(face, count))))
    if edge is None or (isinstance(edge, str) and edge == "face"):
        # Matplotlib's outline has the color of the point. Without a color given that is
        # the next one of Plotly, which has no name: no outline then.
        if width is not None and style["color"] is not None:
            style["line"] = dict(**(mapped or dict(color=style["color"])))
    else:
        style["line"] = dict(color=_colors(edge, count))
    if "line" in style:
        style["line"]["width"] = _widths(width, count)
    return style


def line_marker(kwargs):
    """The markers on a line, or ``None`` for a line without."""
    marker = kwargs.get("marker")
    if marker is None or draws_no_line(marker):
        return None
    symbol = plotly_symbol(marker)
    size = marker_size(marker, kwargs.get("markersize"))
    if _own_marker(marker) == ",":
        size = 1  # a pixel on a line, but a square in a scatter plot
    width = kwargs.get("markeredgewidth")

    def color_of(name):
        color = kwargs.get(name)
        is_line_color = color is None or (isinstance(color, str) and color == "auto")
        return kwargs.get("color") if is_line_color else color

    face, edge = color_of("markerfacecolor"), color_of("markeredgecolor")
    if symbol in LINE_SYMBOLS.values() or _is_none(face):
        # The lines of an open symbol have the color of the marker
        line = dict(width=1 if width is None else width)
        return dict(
            color=plotly_color(edge), symbol=_opened(symbol), size=size, line=line
        )
    style = dict(color=plotly_color(face), symbol=symbol, size=size)
    names = ("markerfacecolor", "markeredgecolor", "markeredgewidth")
    # Without any color, the outline would be dark instead of Plotly's next color
    if _given(kwargs, *names) is not None and (face is not None or edge is not None):
        style["line"] = dict(
            color=plotly_color(edge), width=1 if width is None else width
        )
    return style


def line_mode(kwargs):
    """Plotly's ``mode`` for a line with or without markers."""
    has_marker = line_marker(kwargs) is not None
    if draws_no_line(kwargs.get("linestyle", "solid")):
        return "markers" if has_marker else "none"
    return "lines+markers" if has_marker else "lines"


def arrow_style(kwargs):
    """Color, width and opacity of ``arrow``, for which Plotly has one color.

    ``color`` wins as in Matplotlib, then the inside, which is most of the arrow, then the
    edge. The head keeps its size when the line gets wider.
    """
    face, edge = _given(kwargs, "facecolor"), _given(kwargs, "edgecolor")
    color = next(
        (
            c
            for c in (kwargs.get("color"), face, edge)
            if c is not None and not _is_none(c)
        ),
        None,
    )
    if color is None:
        color = "black" if edge is None else "none"
    style = dict(arrowcolor=plotly_color(color), opacity=kwargs.get("alpha"))
    if kwargs.get("linewidth") is not None:
        width = max(float(kwargs["linewidth"]), 0.1)  # the smallest Plotly takes
        # 2 is Plotly's width, 0.3 its smallest head
        style.update(arrowwidth=width, arrowsize=max(2 / width, 0.3))
    return style


def font_style(kwargs, fontsize):
    """The font of a text; ``fontsize`` is that of the canvas, for sizes such as "large".

    Matplotlib's own text reads the names. A part nobody gave is left to Plotly, which takes
    it from the figure.
    """
    names = [name for group in _FONT_NAMES.values() for name in group]
    given = {
        name: kwargs[name]
        for name in (*names, *_FONT_PROPERTIES)
        if kwargs.get(name) is not None
    }
    with mpl.rc_context({"font.size": fontsize}):
        text = Text(**given)
        values = dict(
            size=text.get_fontsize(),
            weight=text.get_fontweight(),
            # Plotly has no "oblique"
            style="normal" if text.get_fontstyle() == "normal" else "italic",
            family=", ".join(text.get_fontfamily()),
        )
    if values["weight"] not in ("normal", "bold"):  # the only names of Plotly
        weight = weight_dict.get(values["weight"], values["weight"])
        values["weight"] = max(int(weight), 1)
    has_all = any(name in given for name in _FONT_PROPERTIES)
    font = {
        part: values[part]
        for part, group in _FONT_NAMES.items()
        if has_all or any(name in given for name in group)
    }
    return dict(color=plotly_color(kwargs.get("color")), **font)


def stairs_outline(values, edges, baseline):
    """The places along the edges and the heights of ``stairs``, with a gap where there is no value."""
    from matplotlib.patches import StepPatch
    from matplotlib.path import Path

    edges = np.asarray(edges)
    # The edges by their number: they can be dates
    path = StepPatch(values, np.arange(edges.size), baseline=baseline).get_path()
    if not len(path.vertices):
        return edges[:0], np.array([])
    starts = np.flatnonzero(path.codes == Path.MOVETO)[1:]
    numbers, heights = np.insert(path.vertices, starts, np.nan, axis=0).T
    if not starts.size:
        return edges[numbers.astype(int)], heights
    places = [None if np.isnan(n) else edges[int(n)] for n in numbers]
    return np.array(places, dtype=object), heights


def stem_styles(kwargs):
    """Mode, line and marker of the heads, the stems and the baseline of ``stem``.

    Matplotlib reads the three format strings and refuses other names, such as ``color``.
    """
    from matplotlib.figure import Figure

    drawn = Figure().subplots().stem([0], [1], **kwargs)
    (stem_color,), (stem_dash,) = (
        drawn.stemlines.get_colors(),
        drawn.stemlines.get_linestyle(),
    )
    width = float(drawn.stemlines.get_linewidth()[0])

    def line(artist):
        style = dict(
            color=artist.get_color(),
            linestyle=artist.get_linestyle(),
            linewidth=artist.get_linewidth(),
            marker=artist.get_marker(),
            markersize=artist.get_markersize(),
        )
        return dict(
            mode=line_mode(style), line=line_style(style), marker=line_marker(style)
        )

    stems = dict(
        color=plotly_color(stem_color), dash=plotly_dash(stem_dash), width=width
    )
    return line(drawn.markerline), dict(mode="lines", line=stems), line(drawn.baseline)
