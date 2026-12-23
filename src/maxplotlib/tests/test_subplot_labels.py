"""Subplots that are given a label."""

import numpy as np
import pytest

from maxplotlib import Canvas


def make_canvas(labels, diagram=False) -> Canvas:
    canvas = Canvas(ncols=2)
    canvas.add_subplot(col=0, label=labels[0]).plot([0, 1], [0, 1], layer=1)
    if diagram:
        figure = canvas.add_tikzfigure(col=1, label=labels[1])
        figure.add_node(0, 0, content="A", layer=2)
        figure.add_node(2, 1, content="B", layer=2)
    else:
        canvas.add_subplot(col=1, label=labels[1]).plot([0, 1], [1, 0], layer=2)
    return canvas


LABELS = [("left", "right"), ("left", None), ("same", "same")]


def pixels(canvas: Canvas) -> np.ndarray:
    fig, _ = canvas.render()
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())


@pytest.mark.parametrize("labels", LABELS, ids=str)
@pytest.mark.parametrize("diagram", [False, True])
def test_a_label_changes_nothing(labels, diagram, tmp_path) -> None:
    canvas, plain = make_canvas(labels, diagram), make_canvas((None, None), diagram)
    assert canvas.layers == plain.layers == [1, 2]
    np.testing.assert_array_equal(pixels(canvas), pixels(plain))
    canvas.savefig(tmp_path / "a.png")
    assert (tmp_path / "a.png").exists()
    tikz = [c.render(backend="tikzfigure").generate_tikz() for c in (canvas, plain)]
    assert tikz[0] == tikz[1]


@pytest.mark.parametrize("labels", LABELS, ids=str)
def test_other_backends(labels) -> None:
    canvas, plain = make_canvas(labels), make_canvas((None, None))
    assert canvas.render(backend="plotly") == plain.render(backend="plotly")
    texts = [c.render(backend="plotext").build() for c in (canvas, plain)]
    assert texts[0] == texts[1]


@pytest.mark.parametrize("label", [None, "again"])
def test_a_second_subplot_at_a_taken_place_replaces_the_first(label) -> None:
    canvas = make_canvas(("left", "right"))
    second = canvas.add_subplot(row=0, col=0, label=label)
    second.plot([0, 1], [0, 0], layer=5)
    assert canvas.subplot(0, 0) is second
    assert canvas.layers == [2, 5]
    fig, axes = canvas.render()
    assert len(fig.axes) == 2
    assert [len(ax.get_lines()) for ax in fig.axes] == [1, 1]
