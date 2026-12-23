"""Several TikZ figures in one canvas, alone and next to line plots."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pytest

from maxplotlib import Canvas

GRIDS = {
    "1x2": (1, 2, ()),
    "1x2 with a plot": (1, 2, (0,)),
    "2x2": (2, 2, ()),
    "2x2 with plots": (2, 2, (1, 2)),
}


def make_canvas(nrows, ncols, plots):
    """Panel i is a line of slope i + 1, or a diagram A<i> -- B<i> up to height i + 1."""
    canvas = Canvas(nrows=nrows, ncols=ncols, width="12cm", ratio=0.5 * nrows)
    for i in range(nrows * ncols):
        row, col = divmod(i, ncols)
        if i in plots:
            canvas.add_subplot(row=row, col=col).plot([0, 3], [0, 3 * (i + 1)])
            continue
        # The labels are the same in every panel: they belong to their figure.
        diagram = canvas.add_tikzfigure(row=row, col=col)
        a = diagram.add_node(0, 0, label="a", content=f"A{i}", shape="circle")
        b = diagram.add_node(3, i + 1, label="b", content=f"B{i}", shape="rectangle")
        diagram.draw([a, b], color="blue")
    return canvas


def line_end(i, plots):
    return [3, 3 * (i + 1)] if i in plots else [3, i + 1]


@pytest.mark.parametrize("grid", GRIDS.values(), ids=GRIDS)
def test_matplotlib_draws_each_figure_in_its_subplot(grid, tmp_path):
    nrows, ncols, plots = grid
    canvas = make_canvas(*grid)
    canvas.savefig(tmp_path / "figure.png")
    assert (tmp_path / "figure.png").stat().st_size > 0

    _, axes = canvas.render()
    axes = np.reshape(axes, (nrows, ncols))
    for i, ax in enumerate(axes.flat):
        spec = ax.get_subplotspec()
        assert (spec.rowspan.start, spec.colspan.start) == divmod(i, ncols)
        (line,) = ax.lines
        assert line.get_xydata().tolist() == [[0, 0], line_end(i, plots)]
        texts = [] if i in plots else [f"A{i}", f"B{i}"]
        assert [text.get_text() for text in ax.texts] == texts
        assert len(ax.patches) == len(texts)


@pytest.mark.parametrize("grid", GRIDS.values(), ids=GRIDS)
def test_tikzfigure_draws_each_figure_in_its_subplot(grid, tmp_path):
    nrows, ncols, plots = grid
    make_canvas(*grid).savefig(tmp_path / "figure.tikz", backend="tikzfigure")
    tikz = (tmp_path / "figure.tikz").read_text()

    axes = tikz.split(r"\begin{axis}")[1:]
    assert len(axes) == nrows * ncols
    corners = []
    for i, axis in enumerate(axes):
        x, y = re.search(r"at=\{\(([\d.]+)in,([\d.]+)in\)\}", axis).groups()
        corners.append((float(x), float(y)))
        end = ",".join(map(str, line_end(i, plots)))
        assert f"coordinates {{(0,0) ({end})}}" in axis
        texts = [] if i in plots else [f"A{i}", f"B{i}"]
        assert re.findall(r"\{([AB]\d)\}", axis) == texts
    # Row by row from the top, and from left to right in each row.
    lefts = sorted({x for x, _ in corners})
    bottoms = sorted({y for _, y in corners}, reverse=True)
    assert corners == [(x, y) for y in bottoms for x in lefts]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def make_layered_canvas(ratio=0.4):
    canvas = Canvas(ncols=2, width="12cm", ratio=ratio)
    for col in (0, 1):
        diagram = canvas.add_tikzfigure(col=col)
        a = diagram.add_node(0, 0, label="a", content="A", layer=0)
        b = diagram.add_node(3, 1, label="b", content="B", layer=0)
        diagram.draw([a, b], layer=1)
        diagram.add_node(5, 2, label="c", content="C", layer="notes")
    return canvas


def test_layers_of_a_diagram():
    assert set(make_layered_canvas().layers) == {0, 1, "notes"}


@pytest.mark.parametrize("ratio", [0.2, 0.4, 1.5])
@pytest.mark.parametrize(
    "layers, texts, lines",
    [([0], ["A", "B"], 0), ([1], [], 1), (["notes", 1], ["C"], 1), ([7], [], 0)],
)
def test_matplotlib_draws_the_chosen_layers_of_a_diagram(layers, texts, lines, ratio):
    whole, every = make_layered_canvas(ratio).render()
    fig, axes = make_layered_canvas(ratio).render(layers=layers)
    # Matplotlib adapts the limits to the aspect only when it draws.
    whole.canvas.draw()
    fig.canvas.draw()
    for ax, full in zip(np.ravel(axes), np.ravel(every)):
        assert [text.get_text() for text in ax.texts] == texts
        assert len(ax.patches) == len(texts)
        assert len(ax.lines) == lines
        assert not ax.axison
        # The diagram does not move, and all of it fits.
        corners = [(-0.5, -0.5), (5.5, 2.5)]
        pixels = ax.transData.transform(corners)
        np.testing.assert_allclose(pixels, full.transData.transform(corners))
        assert ax.bbox.contains(*pixels[0]) and ax.bbox.contains(*pixels[1])


def make_canvas_with_an_empty_diagram():
    canvas = Canvas(ncols=2)
    canvas.add_tikzfigure(col=0)
    canvas.add_tikzfigure(col=1).add_node(0, 0, content="A")
    return canvas


def test_matplotlib_draws_nothing_for_a_diagram_without_nodes(tmp_path):
    make_canvas_with_an_empty_diagram().savefig(tmp_path / "figure.png")
    _, axes = make_canvas_with_an_empty_diagram().render()
    empty, _ = np.ravel(axes)
    assert not empty.axison
    assert not empty.lines and not empty.patches and not empty.texts


def test_tikzfigure_draws_nothing_for_a_diagram_without_nodes(tmp_path):
    path = tmp_path / "figure.tikz"
    make_canvas_with_an_empty_diagram().savefig(path, backend="tikzfigure")
    empty, _ = path.read_text().split(r"\begin{axis}")[1:]
    assert "hide axis" in empty
    assert r"\addplot" not in empty and r"\node" not in empty
