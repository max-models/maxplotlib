"""The Plotly backend draws the data where Matplotlib draws them."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

X = [0, 1, 2, 4]


@pytest.fixture
def axes():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def _plotly(draw, **subplot):
    canvas, ax = Canvas.subplots(**subplot)
    draw(ax)
    return canvas.get_plotly_fig()


def _stacked_edges(traces):
    """The upper edges Plotly draws: the running sum in each stack group."""
    totals, edges = {}, []
    for trace in traces:
        total = totals.get(trace.stackgroup, 0) + np.asarray(trace.y)
        totals[trace.stackgroup] = total
        edges.append(total)
    return edges


def _at(area, x):
    return area.get_paths()[0].vertices[:, 0] == x


def _matplotlib_edges(collections, x):
    """The upper edge at each ``x`` of the areas of Matplotlib's ``stackplot``."""
    return [
        [area.get_paths()[0].vertices[:, 1][_at(area, value)].max() for value in x]
        for area in collections
    ]


def _segments(fig):
    return [[[s.x0, s.y0], [s.x1, s.y1]] for s in fig.layout.shapes]


# --- stackplot --------------------------------------------------------------------

LAYERS = [[1, 2, 1, 3], [2, 1, 2, 1], [0.5, 0, 1, 4]]


@pytest.mark.parametrize(
    "ys",
    [LAYERS, [np.array(LAYERS)], [LAYERS[0]]],
    ids=["one array per layer", "2D array", "one layer"],
)
def test_stackplot_has_the_edges_of_matplotlib(axes, ys):
    fig = _plotly(lambda ax: ax.stackplot(X, *ys))

    np.testing.assert_allclose(
        _stacked_edges(fig.data), _matplotlib_edges(axes.stackplot(X, *ys), X)
    )


def test_stackplot_scales_every_layer_and_shifts_the_baseline_once():
    canvas = Canvas()
    ax = canvas.add_subplot(yscale=10.0, yshift=3.0)
    ax.stackplot(X, *LAYERS)

    edges = _stacked_edges(canvas.get_plotly_fig().data)

    # the edges and the baseline (first) as a line through them is drawn
    expected = (np.cumsum([[0] * 4, *LAYERS], axis=0) + 3) * 10
    np.testing.assert_allclose(edges, expected)


def test_a_second_stackplot_starts_from_zero():
    def draw(ax):
        ax.stackplot(X, *LAYERS)
        ax.stackplot(X, LAYERS[0])

    np.testing.assert_allclose(_stacked_edges(_plotly(draw).data)[-1], LAYERS[0])


def test_stackplot_with_another_baseline_is_refused():
    def draw(ax):
        ax.stackplot(X, *LAYERS, baseline="wiggle")

    with pytest.raises(NotImplementedError, match="baseline"):
        _plotly(draw)
    canvas, ax = Canvas.subplots()
    draw(ax)
    assert not canvas.plot_plotly(show=False, allow_unsupported=True).data


# --- step -------------------------------------------------------------------------


def _step_points(x, y, shape):
    """The points of a Plotly line of this shape."""
    points = [(x[0], y[0])]
    for x0, y0, x1, y1 in zip(x, y, x[1:], y[1:], strict=False):
        middle = (x0 + x1) / 2
        points += {
            "hv": [(x1, y0)],
            "vh": [(x0, y1)],
            "hvh": [(middle, y0), (middle, y1)],
        }[shape]
        points.append((x1, y1))
    return points


def _turns(points):
    """The ends of a line and the points where it turns."""
    points = [tuple(map(float, point)) for point in points]
    points = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
    inner = [
        p
        for before, p, after in zip(points, points[1:], points[2:], strict=False)
        if not (before[0] == p[0] == after[0] or before[1] == p[1] == after[1])
    ]
    return [points[0], *inner, points[-1]]


@pytest.mark.parametrize("where", [None, "pre", "post", "mid"])
def test_step_turns_where_matplotlib_does(axes, where):
    kwargs = {} if where is None else {"where": where}
    y = [1, 3, 2, 5]
    (line,) = axes.step(X, y, **kwargs)
    (trace,) = _plotly(lambda ax: ax.step(X, y, **kwargs)).data

    np.testing.assert_allclose(
        _turns(_step_points(trace.x, trace.y, trace.line.shape)),
        _turns(line.get_path().vertices),
    )


def test_step_refuses_an_unknown_where():
    with pytest.raises(ValueError, match="'mid', 'post', 'pre'"):
        _plotly(lambda ax: ax.step(X, X, where="hv"))


# --- hlines and vlines --------------------------------------------------------------


@pytest.mark.parametrize("name", ["hlines", "vlines"])
@pytest.mark.parametrize(
    "args",
    [
        ([1, 2, 3], 0, 5),
        ([1, 2, 3], [0, 1, 2], 5),
        ([1, 2, 3], 0, [4, 5, 6]),
        ([1, 2], [0], [4, 5]),
        (1, 0, 5),
        ([], 0, 5),
    ],
)
def test_segments_are_those_of_matplotlib(axes, name, args):
    drawn = [s.tolist() for s in getattr(axes, name)(*args).get_segments()]

    assert _segments(_plotly(lambda ax: getattr(ax, name)(*args))) == drawn


@pytest.mark.parametrize("name", ["hlines", "vlines"])
@pytest.mark.parametrize("args", [([1, 2], [0, 1, 2], 5), (1, [0, 1], 5)])
def test_segments_of_unequal_length_are_refused(axes, name, args):
    with pytest.raises(ValueError):
        getattr(axes, name)(*args)
    with pytest.raises(ValueError):
        _plotly(lambda ax: getattr(ax, name)(*args))


@pytest.mark.parametrize("name", ["hlines", "vlines"])
def test_segments_take_one_style_per_line(name):
    fig = _plotly(
        lambda ax: getattr(ax, name)(
            [1, 2, 3],
            0,
            1,
            colors=["red", (0, 0, 1)],
            linestyles=["--", ":"],
            linewidths=[1, 2, 3],
        )
    )

    lines = [shape.line for shape in fig.layout.shapes]
    assert [line.color for line in lines] == ["red", "rgb(0,0,255)", "red"]
    assert [line.dash for line in lines] == ["dash", "dot", "dash"]
    assert [line.width for line in lines] == [1, 2, 3]


@pytest.mark.parametrize("color", ["red", (1.0, 0, 0)])
def test_segments_take_one_style_for_all(color):
    fig = _plotly(
        lambda ax: ax.hlines([1, 2], 0, 1, colors=color, linestyles=(0, (4, 2)))
    )

    assert len({shape.line.color for shape in fig.layout.shapes}) == 1
    assert {shape.line.dash for shape in fig.layout.shapes} == {"4px,2px"}


def test_labelled_segments_have_one_legend_entry():
    def draw(ax):
        ax.hlines([1, 2], 0, 1, colors=["red", "blue"], label="levels")
        ax.hlines([], 0, 1, label="none")
        ax.set_legend(True)

    assert [trace.name for trace in _plotly(draw).data] == ["levels"]


# --- line styles --------------------------------------------------------------------

STYLES = {
    "-": "solid",
    "solid": "solid",
    "--": "dash",
    "dashed": "dash",
    ":": "dot",
    "dotted": "dot",
    "-.": "dashdot",
    "dashdot": "dashdot",
}
STYLED = {
    "plot": lambda ax, **kw: ax.plot(X, X, **kw),
    "step": lambda ax, **kw: ax.step(X, X, **kw),
    "stairs": lambda ax, **kw: ax.stairs([1, 2], **kw),
    "errorbar": lambda ax, **kw: ax.errorbar(X, X, yerr=1, **kw),
    "triplot": lambda ax, **kw: ax.triplot([0, 1, 0], [0, 0, 1], **kw),
    "axhline": lambda ax, **kw: ax.axhline(1, **kw),
    "axvline": lambda ax, **kw: ax.axvline(1, **kw),
    "axline": lambda ax, **kw: ax.axline((0, 0), slope=1, **kw),
    "hlines": lambda ax, **kw: ax.hlines([1], 0, 1, **kw),
    "vlines": lambda ax, **kw: ax.vlines([1], 0, 1, **kw),
}


def _line_of(fig):
    (artist,) = [*fig.data, *fig.layout.shapes]
    return artist.line


@pytest.mark.parametrize("method", STYLED)
def test_every_method_draws_the_line_style(method):
    for style, dash in STYLES.items():
        fig = _plotly(lambda ax, style=style: STYLED[method](ax, linestyle=style))
        assert _line_of(fig).dash == dash, style


@pytest.mark.parametrize("method", STYLED)
def test_every_method_keeps_width_and_dash_pattern(method):
    fig = _plotly(
        lambda ax: STYLED[method](ax, linestyle=(0, (5, 1.5)), linewidth=2, color="red")
    )

    line = _line_of(fig)
    assert (line.dash, line.width, line.color) == ("10px,3px", 2, "red")


@pytest.mark.parametrize("method", ["axhline", "axvline", "hlines", "vlines"])
def test_css_colors_are_kept(method):
    fig = _plotly(lambda ax: STYLED[method](ax, color="rgb(0,128,0)"))

    assert _line_of(fig).color == "rgb(0,128,0)"


def test_segments_take_a_list_of_css_colors():
    colors = ["rgb(0,128,0)", "hsl(0,100%,50%)"]
    fig = _plotly(lambda ax: ax.hlines([1, 2], 0, 1, colors=colors))

    assert [shape.line.color for shape in fig.layout.shapes] == colors
