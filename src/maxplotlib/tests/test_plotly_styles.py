"""Faces, edges and markers have the color, width and dash of Matplotlib's in Plotly."""

import itertools

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_hex, to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

X = [0, 1, 2]
Y = [1, 3, 2]
AREAS = {
    "bar": lambda ax, **kw: ax.bar(X, Y, **kw),
    "barh": lambda ax, **kw: ax.barh(X, Y, **kw),
    "hist": lambda ax, **kw: ax.hist(X, **kw),
    "scatter": lambda ax, **kw: ax.scatter(X, Y, **kw),
    "fill": lambda ax, **kw: ax.fill(X, Y, **kw),
    "fill_between": lambda ax, **kw: ax.fill_between(X, Y, **kw),
    "fill_betweenx": lambda ax, **kw: ax.fill_betweenx(X, Y, **kw),
    "axhspan": lambda ax, **kw: ax.axhspan(0, 1, **kw),
    "axvspan": lambda ax, **kw: ax.axvspan(0, 1, **kw),
    "stackplot": lambda ax, **kw: ax.stackplot(X, Y, **kw),
    "broken_barh": lambda ax, **kw: ax.broken_barh([(0, 1)], (0, 1), **kw),
}
WITHOUT_DASHES = {"bar", "barh", "gantt", "hist", "scatter", "broken_barh"}
LINES = {
    "plot": lambda ax, **kw: ax.plot(X, Y, **kw),
    "step": lambda ax, **kw: ax.step(X, Y, **kw),
    "errorbar": lambda ax, **kw: ax.errorbar(X, Y, yerr=1, **kw),
}
COLORS = {"color": "red", "facecolor": "blue", "edgecolor": "lime"}
MARKER_COLORS = {
    "color": "red",
    "markerfacecolor": "blue",
    "markeredgecolor": "lime",
}


def _some_of(options):
    return [
        {name: options[name] for name in names}
        for count in range(len(options) + 1)
        for names in itertools.combinations(options, count)
    ]


def _plotly(draw, **kwargs):
    canvas, ax = Canvas.subplots()
    draw(ax, **kwargs)
    return canvas.get_plotly_fig()


def _area(draw, **kwargs):
    """The fill color, edge color, edge width and dash Plotly draws; None without an edge."""
    fig = _plotly(draw, **kwargs)
    (item,) = [*fig.data, *fig.layout.shapes]
    if "marker" in item and item.type in ("bar", "histogram", "scatter"):
        if item.type != "scatter" or item.mode == "markers":
            marker = item.marker
            edge = marker.line
            if item.type == "scatter" and "open" in str(marker.symbol):
                return "rgba(0,0,0,0)", marker.color, edge.width or 1, None
            return marker.color, edge.color, edge.width or 0, None
    return item.fillcolor, item.line.color, item.line.width, item.line.dash


def _artist(result):
    while isinstance(result, (tuple, list)):
        result = result[-1] if isinstance(result[-1], (tuple, list)) else result[0]
        if hasattr(result, "patches"):
            return result.patches[0]
    return result.patches[0] if hasattr(result, "patches") else result


def _matplotlib_area(draw, **kwargs):
    result = draw(Figure().subplots(), **kwargs)
    if isinstance(result, tuple) and len(result) == 3:  # hist
        result = result[2]
    artist = _artist(result)

    def first(colors):
        colors = np.reshape(colors, (-1, 4))
        return tuple(colors[0]) if len(colors) else (0, 0, 0, 0)

    width = float(np.ravel(artist.get_linewidth())[0])
    return first(artist.get_facecolor()), first(artist.get_edgecolor()), width


def _rgba(color):
    if color.startswith("rgba("):
        *rgb, alpha = map(float, color[5:-1].split(","))
        return (*(value / 255 for value in rgb), alpha)
    return to_rgba(color)


# --- areas --------------------------------------------------------------------------


@pytest.mark.parametrize("method", AREAS)
@pytest.mark.parametrize("width", [None, 3])
@pytest.mark.parametrize("colors", _some_of(COLORS), ids="+".join)
def test_faces_and_edges_are_those_of_matplotlib(method, colors, width):
    style = colors if width is None else {**colors, "linewidth": width}
    face, edge, edge_width, _ = _area(AREAS[method], **style)
    expected_face, expected_edge, expected_width = _matplotlib_area(
        AREAS[method], **style
    )

    if {"color", "facecolor"} & colors.keys():
        assert _rgba(face) == expected_face
    else:
        assert face is None  # the next color of Plotly
    has_edge = expected_edge[3] > 0
    if method == "scatter" and not edge_width:
        # Matplotlib's outline has the color of the point: nothing to see
        assert expected_edge == expected_face
        has_edge = False
    assert bool(edge_width) == has_edge
    if has_edge:
        assert _rgba(edge) == expected_edge
        assert edge_width == expected_width


@pytest.mark.parametrize("method", AREAS)
@pytest.mark.parametrize("edge", [{}, {"edgecolor": "lime"}], ids=["alone", "edge"])
def test_no_face_is_transparent(method, edge):
    face, edge_color, width, _ = _area(AREAS[method], facecolor="none", **edge)

    assert _rgba(face)[3] == 0
    if edge:
        assert (edge_color, width) == ("lime", 1)
    else:
        assert not width or _rgba(edge_color)[3] == 0


@pytest.mark.parametrize("method", AREAS)
def test_no_edge_is_not_drawn(method):
    _, edge, width, _ = _area(
        AREAS[method], facecolor="blue", edgecolor="none", linewidth=3
    )
    assert not width or _rgba(edge)[3] == 0


@pytest.mark.parametrize("method", [name for name in AREAS if name != "scatter"])
def test_dashes_of_edges(method):
    *_, dash = _area(AREAS[method], edgecolor="lime", linestyle="--")
    assert dash == (None if method in WITHOUT_DASHES else "dash")


@pytest.mark.parametrize("method", AREAS)
def test_alpha_is_for_the_face_and_the_edge(method):
    fig = _plotly(AREAS[method], alpha=0.5, facecolor="blue", edgecolor="lime")
    (item,) = [*fig.data, *fig.layout.shapes]
    opacity = item.marker.opacity if method == "scatter" else item.opacity
    assert opacity == 0.5


@pytest.mark.parametrize("method", ["fill", "fill_between", "fill_betweenx"])
def test_the_outline_is_closed(method):
    (trace,) = _plotly(AREAS[method], edgecolor="lime").data
    assert (trace.x[0], trace.y[0]) == (trace.x[-1], trace.y[-1])
    assert trace.mode == "lines"  # no markers at the corners


def test_gantt_has_faces_and_edges():
    (trace,) = _plotly(
        lambda ax: ax.gantt(
            ["a", "b"], [0, 1], [1, 1], fc="blue", color="red", ec="lime", lw=3
        )
    ).data
    marker = trace.marker
    assert (marker.color, marker.line.color, marker.line.width) == ("blue", "lime", 3)


# --- one value per item ----------------------------------------------------------------


@pytest.mark.parametrize("method", ["bar", "barh", "scatter"])
def test_one_style_per_bar_or_point(method):
    style = {"facecolor": ["red", (0, 0, 1)], "edgecolor": ["lime", "none"]}
    (trace,) = _plotly(AREAS[method], linewidth=[1, 2, 3], **style).data

    assert list(trace.marker.color) == ["red", "rgb(0,0,255)", "red"]
    assert list(trace.marker.line.color) == ["lime", "rgba(0,0,0,0)", "lime"]
    assert list(trace.marker.line.width) == [1, 2, 3]


def test_one_style_per_range_of_broken_barh():
    traces = _plotly(
        lambda ax: ax.broken_barh(
            [(0, 1), (2, 1), (4, 1)],
            (0, 1),
            facecolors=["red", "blue"],
            edgecolors="face",
            linewidths=[1, 2, 3],
        )
    ).data
    assert [trace.marker.color for trace in traces] == ["red", "blue", "red"]
    assert [trace.marker.line.color for trace in traces] == ["red", "blue", "red"]
    assert [trace.marker.line.width for trace in traces] == [1, 2, 3]
    # A bar with an offset is not moved beside the others
    assert [(trace.y[0], trace.offset) for trace in traces] == [(0.5, -0.5)] * 3


def test_one_style_per_layer_of_a_stackplot():
    layers = [Y, Y]

    def draw(ax, **kwargs):
        ax.stackplot(X, *layers, colors=["red", "blue"], **kwargs)

    traces = _plotly(draw, edgecolor=["lime", "black"], linestyle=["--", ":"]).data
    assert [trace.fillcolor for trace in traces] == ["red", "blue"]
    assert [trace.line.color for trace in traces] == ["lime", "black"]
    assert [trace.line.dash for trace in traces] == ["dash", "dot"]
    assert [t.fillcolor for t in _plotly(draw, facecolor="lime").data] == ["lime"] * 2


def test_points_colored_by_value_have_an_outline_of_their_color():
    (trace,) = _plotly(AREAS["scatter"], c=[1, 2, 3], vmin=0, linewidth=3).data
    marker = trace.marker
    assert list(marker.line.color) == list(marker.color) == [1, 2, 3]
    assert marker.line.colorscale == marker.colorscale
    assert (marker.line.cmin, marker.line.width) == (0, 3)


def test_c_of_a_scatter_plot_wins_over_facecolor():
    with pytest.warns(UserWarning, match="c has precedence"):
        expected, *_ = _matplotlib_area(AREAS["scatter"], c="red", facecolor="blue")
    face, *_ = _area(AREAS["scatter"], c="red", facecolor="blue")
    assert _rgba(face) == expected


@pytest.mark.parametrize("color", [("red", 0.5), (1, 0, 0, 0.5)])
def test_colors_with_alpha(color):
    face, *_ = _area(AREAS["fill"], facecolor=color)
    assert _rgba(face) == (1, 0, 0, 0.5)


# --- markers on lines -------------------------------------------------------------------


def _matplotlib_line(draw, **kwargs):
    result = draw(Figure().subplots(), **kwargs)
    return result[0]


@pytest.mark.parametrize("method", LINES)
@pytest.mark.parametrize("width", [None, 3])
@pytest.mark.parametrize("face", ["blue", "none"])
@pytest.mark.parametrize("colors", _some_of(MARKER_COLORS), ids="+".join)
def test_markers_are_those_of_matplotlib(method, colors, face, width):
    style = {"marker": "s", "markersize": 9, **colors}
    if "markerfacecolor" in colors:
        style["markerfacecolor"] = face
    if width is not None:
        style["markeredgewidth"] = width
    line = _matplotlib_line(LINES[method], **style)
    (trace,) = _plotly(LINES[method], **style).data
    marker = trace.marker

    assert trace.mode == "lines+markers"
    assert marker.size == 9
    given = colors.keys()
    if style.get("markerfacecolor") == "none":
        assert marker.symbol == "square-open"  # its outline has the marker's color
        edge = marker.color
    else:
        assert marker.symbol == "square"
        if {"color", "markerfacecolor"} & given:
            assert to_hex(marker.color) == to_hex(line.get_markerfacecolor())
        else:
            assert marker.color is None
        edge = marker.line.color
    if {"color", "markeredgecolor"} & given and (len(given) > 1 or width):
        assert to_hex(edge) == to_hex(line.get_markeredgecolor())
        assert marker.line.width == line.get_markeredgewidth()


@pytest.mark.parametrize("method", LINES)
@pytest.mark.parametrize("marker", ["x", "+"])
def test_markers_without_a_face_have_the_edge_color(method, marker):
    style = {"marker": marker, "markeredgecolor": "lime", "markerfacecolor": "blue"}
    (thin,) = _plotly(LINES[method], markeredgewidth=3, **style).data
    (plain,) = _plotly(LINES[method], **style).data

    assert thin.marker.color == plain.marker.color == "lime"
    assert thin.marker.symbol == {"x": "x", "+": "cross"}[marker] + "-thin-open"
    assert thin.marker.line.width == 3


@pytest.mark.parametrize("method", LINES)
def test_a_line_without_markers_or_without_a_line(method):
    (no_marker,) = _plotly(LINES[method], marker="None").data
    (no_line,) = _plotly(LINES[method], marker="o", linestyle="none").data
    assert (no_marker.mode, no_line.mode) == ("lines", "markers")


@pytest.mark.parametrize("method", LINES)
def test_alpha_of_a_line(method):
    (trace,) = _plotly(LINES[method], marker="o", alpha=0.5).data
    assert trace.opacity == 0.5


# --- arrow ----------------------------------------------------------------------------


@pytest.mark.parametrize("colors", _some_of(COLORS), ids="+".join)
def test_an_arrow_has_a_color_of_matplotlibs(colors):
    fig = _plotly(lambda ax: ax.arrow(0, 0, 1, 1, **colors))
    artist = Figure().subplots().arrow(0, 0, 1, 1, **colors)
    # one color in Plotly: the inside when it is given, else the edge
    has_face = {"color", "facecolor"} & colors.keys()
    expected = artist.get_facecolor() if has_face else artist.get_edgecolor()
    assert to_rgba(fig.layout.annotations[0].arrowcolor) == expected


def test_width_and_alpha_of_an_arrow():
    def draw(ax, **kwargs):
        ax.arrow(0, 0, 1, 1, **kwargs)

    (arrow,) = _plotly(draw, linewidth=4, alpha=0.5).layout.annotations
    assert (arrow.arrowwidth, arrow.opacity) == (4, 0.5)
    assert arrow.arrowwidth * arrow.arrowsize == 2  # the head keeps its size
    (thin,) = _plotly(draw, linewidth=0, facecolor="none").layout.annotations
    assert thin.arrowwidth == 0.1
    (hidden,) = _plotly(draw, facecolor="none", edgecolor="none").layout.annotations
    assert _rgba(hidden.arrowcolor)[3] == 0


def test_an_arrow_takes_a_color_as_an_array():
    fig = _plotly(lambda ax: ax.arrow(0, 0, 1, 1, facecolor=np.array([1, 0, 0])))
    assert fig.layout.annotations[0].arrowcolor == "rgb(255,0,0)"
