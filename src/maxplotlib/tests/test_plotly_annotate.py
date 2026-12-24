"""``annotate`` in the Plotly backend has the arrow and the text of Matplotlib's."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

from maxplotlib import Canvas  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _note(draw):
    canvas, ax = Canvas.subplots()
    draw(ax)
    (note,) = canvas.get_plotly_fig().layout.annotations
    return note


ANCHORS = {
    "left": "left",
    "center": "center",
    "right": "right",
    "baseline": "bottom",
    "bottom": "bottom",
    "center_baseline": "middle",
    "top": "top",
}


def _middle(name):
    return "middle" if name == "center" else ANCHORS[name]


@pytest.mark.parametrize("scale", ["linear", "log"])
@pytest.mark.parametrize("xytext", [None, (2, 8)])
@pytest.mark.parametrize("arrow", [{}, {"arrowprops": None}, {"arrowprops": {}}])
def test_the_arrow_and_the_text_are_those_of_matplotlib(arrow, xytext, scale):
    def draw(ax):
        ax.set_xlim(1, 10)
        ax.set_ylim(1, 10)
        ax.set_xscale(scale)
        ax.set_yscale(scale)
        return ax.annotate("t", (5, 5), xytext=xytext, **arrow)

    note = _note(draw)
    fig, axes = plt.subplots()
    expected = draw(axes)
    fig.canvas.draw()

    def drawn(x, y):
        return (10**x, 10**y) if scale == "log" else (x, y)

    assert note.showarrow == (expected.arrow_patch is not None)
    if note.showarrow:
        assert drawn(note.x, note.y) == pytest.approx(expected.xy)
        assert (note.axref, note.ayref) == ("x", "y")
        assert drawn(note.ax, note.ay) == pytest.approx(expected.xyann)
    else:
        assert drawn(note.x, note.y) == pytest.approx(expected.xyann)
        assert (note.ax, note.ay) == (None, None)
    assert note.xanchor == ANCHORS[expected.get_ha()]
    assert note.yanchor == _middle(expected.get_va())


@pytest.mark.parametrize("arrow", [{}, {"arrowprops": {}}])
@pytest.mark.parametrize(
    "names", [("ha", "va"), ("horizontalalignment", "verticalalignment")]
)
@pytest.mark.parametrize("ha", ["left", "center", "right"])
@pytest.mark.parametrize("va", ["top", "center", "baseline", "center_baseline"])
def test_the_text_is_aligned_as_asked(ha, va, names, arrow):
    note = _note(
        lambda ax: ax.annotate(
            "t", (1, 1), (2, 2), **dict(zip(names, (ha, va))), **arrow
        )
    )

    assert (note.xanchor, note.yanchor) == (ANCHORS[ha], _middle(va))


@pytest.mark.parametrize("unit", ["points", "pixels"])
def test_text_at_an_offset_from_the_point(unit):
    def note(**arrow):
        return _note(
            lambda ax: (
                ax.set_xscale("log"),
                ax.annotate(
                    "t", (100, 1), (3, 4), textcoords=f"offset {unit}", **arrow
                ),
            )
        )

    plain = note()
    assert (plain.x, plain.y, plain.xshift, plain.yshift) == (2, 1, 3, 4)
    assert plain.showarrow is False
    arrow = note(arrowprops={})
    # Plotly counts pixels downwards
    assert (arrow.x, arrow.y, arrow.ax, arrow.ay) == (2, 1, 3, -4)
    assert (arrow.showarrow, arrow.axref, arrow.ayref) == (True, None, None)


@pytest.mark.parametrize(
    "coords",
    [
        {"xycoords": "axes fraction"},
        {"textcoords": "axes fraction"},
        {"textcoords": "figure points"},
    ],
)
def test_other_coordinates_are_refused(coords):
    with pytest.raises(NotImplementedError, match="coords"):
        _note(lambda ax: ax.annotate("t", (0, 0), (1, 1), **coords))


def test_an_annotation_on_a_twin():
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [0, 1])
    canvas.twinx().annotate("t", (0.5, 5), (0.2, 8), arrowprops={})

    (note,) = canvas.get_plotly_fig().layout.annotations
    assert (note.xref, note.yref, note.axref, note.ayref) == ("x", "y2", "x", "y2")


def test_shift_and_scale_move_the_text_with_the_point():
    canvas = Canvas()
    ax = canvas.add_subplot(xshift=1.0, yscale=10.0)
    ax.annotate("t", (1, 2), (3, 4), arrowprops={})
    ax.annotate("t", (1, 2), (3, 4))

    arrow, plain = canvas.get_plotly_fig().layout.annotations
    np.testing.assert_allclose((arrow.x, arrow.y, arrow.ax, arrow.ay), (2, 20, 4, 40))
    np.testing.assert_allclose((plain.x, plain.y), (4, 40))


def test_a_web_figure_keeps_the_text_without_an_arrow():
    canvas, ax = Canvas.subplots()
    ax.annotate("t", (0, 0))

    (note,) = json.loads(canvas.to_json())["layout"]["annotations"]
    assert (note["text"], note["showarrow"], note["xanchor"]) == ("t", False, "left")


# --- arrow styles -------------------------------------------------------------------


def _arrow(arrowprops, **kwargs):
    """The Plotly annotation and Matplotlib's arrow for the same ``annotate``."""

    def draw(ax):
        return ax.annotate("t", (0, 0), (1, 1), arrowprops=arrowprops, **kwargs)

    note = _note(draw)
    fig, ax = plt.subplots()
    patch = draw(ax).arrow_patch
    fig.canvas.draw()
    return note, patch


def _rgba(color):
    """A Plotly color as Matplotlib's numbers."""
    if color.startswith("rgb"):
        red, green, blue, *alpha = map(
            float, color[color.index("(") + 1 : -1].split(",")
        )
        return (red / 255, green / 255, blue / 255, *(alpha or [1]))
    return to_rgba(color)


LINES = {
    "-": "none",
    "->": "end",
    "<-": "start",
    "<->": "end+start",
    "-|>": "end",
    "<|-": "start",
    "<|-|>": "end+start",
    "->,head_width=1": "end",
}
COLORS = [
    {},
    {"color": "red"},
    {"color": "C1", "lw": 3},
    {"ec": "red", "fc": "blue", "linewidth": 2},
    {"edgecolor": (0, 1, 0), "facecolor": "tab:blue"},
    {"color": "red", "alpha": 0.5},
    {"alpha": 0.5},
    {"color": "red", "ec": "blue", "fc": "green"},
    {"color": "red", "edgecolor": "blue", "facecolor": "green"},
]


@pytest.mark.filterwarnings("ignore:Setting the 'color' property")
@pytest.mark.parametrize("colors", COLORS, ids=str)
@pytest.mark.parametrize("style", LINES)
def test_a_line_arrow_has_the_heads_color_and_width_of_matplotlib(style, colors):
    note, patch = _arrow({"arrowstyle": style, **colors})

    assert note.arrowside == LINES[style]
    assert _rgba(note.arrowcolor) == pytest.approx(patch.get_edgecolor(), abs=0.01)
    assert note.arrowwidth == patch.get_linewidth()
    # Plotly's heads are 5 line widths wide
    head = 2 * patch.get_arrowstyle().head_width * patch.get_mutation_scale()
    width = 5 * note.arrowsize * note.arrowwidth
    assert width == pytest.approx(max(head + note.arrowwidth, 1.5 * note.arrowwidth))
    assert note.startarrowsize == note.arrowsize


@pytest.mark.filterwarnings("ignore:Setting the 'color' property")
@pytest.mark.parametrize("colors", COLORS, ids=str)
@pytest.mark.parametrize(
    "shape",
    [
        {},
        {"width": 2, "headwidth": 8, "headlength": 5, "shrink": 0.05},
        {"arrowstyle": "simple"},
        {"arrowstyle": "simple,tail_width=1,head_width=3"},
        {"arrowstyle": "fancy", "mutation_scale": 20},
    ],
    ids=str,
)
def test_an_area_arrow_has_the_color_and_width_of_matplotlib(shape, colors):
    note, patch = _arrow({**shape, **colors})

    style, scale = patch.get_arrowstyle(), patch.get_mutation_scale()
    assert note.arrowside == "end"
    assert _rgba(note.arrowcolor) == pytest.approx(patch.get_facecolor(), abs=0.01)
    assert note.arrowwidth == pytest.approx(style.tail_width * scale)
    width = 5 * note.arrowsize * note.arrowwidth
    # Plotly has no smaller heads
    assert width == pytest.approx(max(style.head_width * scale, 1.5 * note.arrowwidth))


@pytest.mark.parametrize(
    ("name", "size"), [("fontsize", 20), ("size", 20), ("size", "large")]
)
def test_the_head_grows_with_the_text(name, size):
    note, patch = _arrow({"arrowstyle": "->"}, **{name: size})
    head = 0.4 * patch.get_mutation_scale() + 1
    assert 5 * note.arrowsize == pytest.approx(head)


def test_a_css_color_that_matplotlib_refuses():
    for props in ({"arrowstyle": "->"}, {}, {"alpha": 0.5}):
        note = _note(
            lambda ax: ax.annotate(
                "t", (0, 0), (1, 1), arrowprops={**props, "color": "rgb(0,128,0)"}
            )
        )
        assert note.arrowcolor == "rgb(0,128,0)"


@pytest.mark.parametrize("nothing", [{"lw": 0}, {"color": "none"}])
def test_an_arrow_without_a_line_is_not_seen(nothing):
    note, _ = _arrow({"arrowstyle": "->", **nothing})
    assert _rgba(note.arrowcolor)[3] == 0


@pytest.mark.parametrize("style", ["]-[", "|-|", "]->", "<-[", "wedge"])
def test_brackets_and_wedges_are_refused(style):
    with pytest.raises(NotImplementedError, match="arrow style"):
        _arrow({"arrowstyle": style})


def test_unknown_options_are_refused_as_by_matplotlib():
    with pytest.raises(AttributeError, match="nonsense"):
        _arrow({"nonsense": 1})


def test_the_options_of_the_caller_stay_as_they_are():
    props = {"arrowstyle": "->", "color": "red", "relpos": (0, 0)}
    before = dict(props)
    _arrow(props, textcoords="data")
    assert props == before
