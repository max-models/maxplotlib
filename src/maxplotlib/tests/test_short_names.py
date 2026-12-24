"""Matplotlib's short names of a style mean the same as the long ones in every method."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

X = [0, 1, 2]
Z = [[1, 2, 3], [4, 5, 6]]
LINE = {"ls": "--", "lw": 3, "c": "red"}
MARKER = {"marker": "o", "ms": 9, "mec": "red", "mfc": "blue", "mew": 2}
AREA = {"ls": "--", "lw": 3, "ec": "red", "fc": "blue"}
LONG = {
    "ls": "linestyle",
    "lw": "linewidth",
    "c": "color",
    "ms": "markersize",
    "mec": "markeredgecolor",
    "mfc": "markerfacecolor",
    "mew": "markeredgewidth",
    "ec": "edgecolor",
    "fc": "facecolor",
}
METHODS = {
    "plot": ((X, X), LINE | MARKER),
    "add_line": ((X, X), LINE | MARKER),
    "step": ((X, X), LINE | MARKER),
    "errorbar": ((X, X, [1, 1, 1]), LINE | MARKER),
    "triplot": (([0, 1, 0], [0, 0, 1]), LINE | MARKER),
    "axhline": ((1,), LINE),
    "axvline": ((1,), LINE),
    "axline": (((0, 0), (1, 1)), LINE),
    "hlines": ((1, 0, 1), LINE),
    "vlines": ((1, 0, 1), LINE),
    "stairs": ((X,), LINE),
    "eventplot": ((X,), LINE),
    "quiver": ((X, X, X, X), LINE),
    "scatter": ((X, X), AREA),
    "bar": ((X, X), AREA),
    "barh": ((X, X), AREA),
    "gantt": ((["a"], [0], [1]), AREA),
    "hist": ((X,), AREA),
    "broken_barh": (([(0, 1)], (0, 1)), AREA),
    "fill": ((X, X), AREA),
    "fill_between": ((X, X), AREA),
    "fill_betweenx": ((X, X), AREA),
    "stackplot": ((X, X), {"ls": "--", "lw": 3, "ec": "red"}),
    "axhspan": ((0, 1), AREA),
    "axvspan": ((0, 1), AREA),
    "arrow": ((0, 0, 1, 1), AREA),
    "spy": ((Z,), {"ms": 9}),
    "text": ((0, 0, "t"), {"c": "red"}),
    "annotate": (("t", (0, 0)), {"c": "red"}),
}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _drawn(method, args, style):
    """The Plotly figure of one call, and the Matplotlib picture."""
    canvas, ax = Canvas.subplots()
    getattr(ax, method)(*args, **style)
    fig, _ = canvas.render(backend="matplotlib")
    fig.canvas.draw()
    return canvas.get_plotly_fig().to_dict(), bytes(fig.canvas.buffer_rgba())


@pytest.mark.parametrize("method", METHODS)
def test_short_and_long_names_draw_the_same(method):
    args, short = METHODS[method]
    given = dict(short)
    long = {LONG.get(name, name): value for name, value in short.items()}

    short_plotly, short_picture = _drawn(method, args, short)
    long_plotly, long_picture = _drawn(method, args, long)
    assert str(short_plotly) == str(long_plotly)
    assert short_picture == long_picture
    assert short == given


@pytest.mark.parametrize("method", ["axhline", "hlines", "step"])
def test_the_line_has_the_style(method):
    figure, _ = _drawn(method, *METHODS[method])
    (item,) = figure["layout"].get("shapes") or figure["data"]
    line = item["line"]
    assert (line["color"], line["dash"], line["width"]) == ("red", "dash", 3)


def test_c_of_a_scatter_plot_stays():
    canvas, ax = Canvas.subplots()
    ax.scatter(X, X, c=[1, 2, 3], lw=2)
    ax.scatter(X, X, c="blue", color="red")

    values, colors = (line["kwargs"] for line in ax.line_data)
    assert values == {"c": [1, 2, 3], "linewidth": 2}
    assert colors == {"c": "blue", "color": "red"}
    assert list(canvas.get_plotly_fig().data[0].marker.color) == [1, 2, 3]


@pytest.mark.parametrize("method", [name for name in METHODS if name != "spy"])
def test_both_names_at_once_are_refused(method):
    args, short = METHODS[method]
    name = "c" if "c" in short else "ec"
    _, ax = Canvas.subplots()
    with pytest.raises(TypeError, match=f"'{LONG[name]}'.*aliases"):
        getattr(ax, method)(*args, **{name: "red", LONG[name]: "blue"})


@pytest.mark.parametrize("name", ["lw", "line_width"])
def test_a_patch_takes_the_short_names(name):
    canvas, ax = Canvas.subplots()
    ax.add_patch(Rectangle((0, 0), 1, 1), **{name: 4, "ec": "red"})

    canvas.render(backend="matplotlib")
    (patch,) = canvas._matplotlib_axes[0, 0].patches
    assert patch.get_linewidth() == 4
    assert patch.get_edgecolor() == (1, 0, 0, 1)


def test_an_imported_figure_keeps_its_styles():
    _, ax = plt.subplots()
    ax.plot(X, X, ls="--", lw=3, c="red")
    ax.scatter(X, X, c=[1, 2, 3], ec="red", lw=2)
    canvas = Canvas.from_matplotlib(ax.figure)

    line, points = canvas.get_plotly_fig().data
    assert line.line.dash not in (None, "solid")
    assert line.line.width == 3
    assert len(set(points.marker.color)) == 3  # still one color per value
