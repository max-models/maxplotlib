"""``annotate`` in the Plotly backend has the arrow and the text of Matplotlib's."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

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
