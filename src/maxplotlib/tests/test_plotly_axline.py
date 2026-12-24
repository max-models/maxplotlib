"""``axline`` in the Plotly backend is the line Matplotlib draws."""

import datetime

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


def _range(axis):
    return [10**end if axis.type == "log" else end for end in axis.range]


def _ends(shape, xaxis, yaxis):
    """The ends of a Plotly line in data coordinates."""
    ends = np.array([[shape.x0, shape.y0], [shape.x1, shape.y1]], dtype=float)
    for column, (ref, axis) in enumerate(((shape.xref, xaxis), (shape.yref, yaxis))):
        if ref.endswith("domain"):
            ends[:, column] = _range(axis)
    return ends


def _matplotlib_ends(ax):
    """The ends of the ``axline`` in the limits of Matplotlib's axes."""
    line = ax.lines[-1]
    ends = line.get_transform().transform([[0, 0], [1, 1]])
    return ax.transData.inverted().transform(ends)


def _assert_same_line(shape, xaxis, yaxis, reference):
    drawn = _ends(shape, xaxis, yaxis)
    expected = _matplotlib_ends(reference)
    np.testing.assert_allclose(
        sorted(drawn.tolist()), sorted(expected.tolist()), rtol=1e-6, atol=1e-9
    )


LINES = {
    "slope": lambda ax: ax.axline((0, 1), slope=2),
    "falling": lambda ax: ax.axline((1, 5), slope=-0.5),
    "steep": lambda ax: ax.axline((4, 0), slope=1000),
    "points": lambda ax: ax.axline((1, 1), (3, 4)),
    "points backwards": lambda ax: ax.axline((3, 4), (1, 1)),
}
LIMITS = {
    "none": lambda ax: None,
    "both": lambda ax: (ax.set_xlim(0.5, 8), ax.set_ylim(0.5, 9)),
    "one end": lambda ax: (ax.set_xlim(right=8), ax.set_ylim(0.5)),
    "backwards": lambda ax: ax.set_xlim(8, 0.5),
    "inverted": lambda ax: ax.invert_yaxis(),
    "inverted end": lambda ax: (ax.set_xlim(left=2), ax.invert_xaxis()),
}


def _both(draw):
    """The Plotly layout of one subplot, and Matplotlib's axes after the same calls."""
    canvas, ax = Canvas.subplots()
    draw(ax)
    _, reference = plt.subplots()
    draw(reference)
    return canvas.get_plotly_fig().layout, reference


@pytest.mark.parametrize("limits", LIMITS)
@pytest.mark.parametrize("line", LINES)
def test_a_sloped_line_is_that_of_matplotlib(line, limits):
    def draw(ax):
        ax.plot([0, 10], [0, 10])
        LIMITS[limits](ax)
        LINES[line](ax)

    layout, reference = _both(draw)
    assert _range(layout.xaxis) == pytest.approx(reference.get_xlim())
    assert _range(layout.yaxis) == pytest.approx(reference.get_ylim())
    _assert_same_line(layout.shapes[0], layout.xaxis, layout.yaxis, reference)


@pytest.mark.parametrize("limits", ["both", "backwards"])
@pytest.mark.parametrize(
    "line",
    [
        lambda ax: ax.axline((1, 2), slope=0),
        lambda ax: ax.axline((1, 2), (5, 2)),
        lambda ax: ax.axline((3, 0), (3, 1)),
        lambda ax: ax.axline((3, 0), slope=np.inf),
    ],
    ids=["slope 0", "level points", "upright points", "infinite slope"],
)
def test_level_and_upright_lines_are_those_of_matplotlib(line, limits):
    def draw(ax):
        LIMITS["both"](ax)
        LIMITS[limits](ax)
        line(ax)

    layout, reference = _both(draw)
    _assert_same_line(layout.shapes[0], layout.xaxis, layout.yaxis, reference)


def test_a_level_line_leaves_the_ranges_to_plotly():
    canvas, ax = Canvas.subplots()
    ax.plot([datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)], [0, 2])
    ax.axline((0, 1), slope=0)

    layout = canvas.get_plotly_fig().layout
    assert (layout.xaxis.range, layout.yaxis.range) == (None, None)
    shape = layout.shapes[0]
    assert (shape.xref, shape.y0, shape.y1) == ("x domain", 1, 1)


@pytest.mark.parametrize("scales", [("log", "log"), ("log", None), (None, "log")])
@pytest.mark.parametrize("limits", ["none", "both", "one end", "backwards"])
def test_a_line_is_straight_on_log_axes(scales, limits):
    def draw(ax):
        if scales[0]:
            ax.set_xscale(scales[0])
        if scales[1]:
            ax.set_yscale(scales[1])
        ax.plot([1, 100], [1, 1000])
        LIMITS[limits](ax)
        ax.axline((1, 2), (5, 8))

    layout, reference = _both(draw)
    _assert_same_line(layout.shapes[0], layout.xaxis, layout.yaxis, reference)


def test_a_limit_of_zero_on_a_log_axis_is_that_of_matplotlib():
    canvas, ax = Canvas.subplots()
    ax.set_xscale("log")
    ax.plot([1, 100], [0, 1])
    ax.set_xlim(0, 50)
    ax.axline((1, 0), (10, 1))

    with pytest.warns(UserWarning, match="not on a log axis"):
        axis = canvas.get_plotly_fig().layout.xaxis
    assert _range(axis) == pytest.approx([100**-0.05, 50])


def test_a_symlog_line_is_straight_between_its_points_as_drawn():
    canvas, ax = Canvas.subplots()
    ax.plot([-100, 100], [0, 1])
    ax.set_xscale("symlog")
    ax.set_ylim(0, 1)
    ax.axline((0, 0), (99, 1))

    layout = canvas.get_plotly_fig().layout
    shape = layout.shapes[0]
    assert (shape.y1 - shape.y0) / (shape.x1 - shape.x0) == pytest.approx(0.5)
    assert (shape.x0, shape.x1) == pytest.approx((0, 2))
    low, high = canvas.render(backend="matplotlib")[1][0][0].get_xlim()
    assert list(layout.xaxis.range) == pytest.approx(
        [-np.log10(1 - low), np.log10(1 + high)]
    )


@pytest.mark.parametrize("scale", ["log", "symlog"])
def test_a_slope_needs_linear_axes(scale):
    canvas, ax = Canvas.subplots()
    ax.axline((1, 1), slope=1)
    ax.set_yscale(scale)

    with pytest.raises(TypeError, match="non-linear"):
        canvas.get_plotly_fig()


@pytest.mark.parametrize("points", [{}, {"xy2": (2, 2), "slope": 1}])
def test_two_points_or_a_slope(points):
    canvas, ax = Canvas.subplots()
    ax.axline((1, 1), **points)

    with pytest.raises(TypeError, match="Exactly one"):
        canvas.get_plotly_fig()


def test_two_equal_points_are_refused():
    canvas, ax = Canvas.subplots()
    ax.axline((1, 1), (1, 1))

    with pytest.raises(ValueError, match="identical"):
        canvas.get_plotly_fig()


def test_a_point_that_is_not_on_a_log_axis():
    canvas, ax = Canvas.subplots()
    ax.set_xscale("log")
    ax.axline((0, 1), (1, 2))

    with pytest.warns(UserWarning, match="axline is left out"):
        assert not canvas.get_plotly_fig().layout.shapes


def test_a_line_that_misses_the_limits_is_left_out():
    canvas, ax = Canvas.subplots()
    ax.axhline(0.5)
    ax.axline((0, 5), slope=1, color="red")
    ax.axline((0, 0), slope=1, color="blue")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    shapes = canvas.get_plotly_fig().layout.shapes
    assert [shape.line.color for shape in shapes][1:] == ["blue"]


def test_shift_and_scale_move_the_line_with_the_data():
    canvas = Canvas()
    ax = canvas.add_subplot(xshift=1.0, xscale=2.0, yshift=-1.0, yscale=10.0)
    ax.plot([0, 1], [0, 3])
    ax.axline((0, 0), slope=3)
    ax.axline((0, 0), (1, 3))

    fig = canvas.get_plotly_fig()
    (x0, x1), (y0, y1) = fig.data[0].x, fig.data[0].y
    for shape in fig.layout.shapes:
        slope = (shape.y1 - shape.y0) / (shape.x1 - shape.x0)
        assert slope == pytest.approx((y1 - y0) / (x1 - x0))
        assert shape.y0 + slope * (x0 - shape.x0) == pytest.approx(y0)


@pytest.mark.parametrize("on_twin", [False, True])
def test_a_line_beside_a_twin(on_twin):
    canvas, ax = Canvas.subplots()
    twin = canvas.twinx()
    _, reference = plt.subplots()
    reference_twin = reference.twinx()
    for first, second in ((ax, twin), (reference, reference_twin)):
        first.plot([0, 10], [0, 10])
        second.plot([0, 12], [100, 200])
        second.set_xlim(left=1)
        (second if on_twin else first).axline((0, 5), slope=12 if on_twin else 1)

    layout = canvas.get_plotly_fig().layout
    _assert_same_line(
        layout.shapes[0],
        layout.xaxis,
        layout.yaxis2 if on_twin else layout.yaxis,
        reference_twin if on_twin else reference,
    )


@pytest.mark.parametrize("share", [True, False])
def test_cells_with_shared_axes(share):
    canvas, cells = Canvas.subplots(ncols=2, sharex=share, sharey=share)
    _, references = plt.subplots(ncols=2, sharex=share, sharey=share)
    for first, second in (cells, references):
        first.plot([0, 1], [0, 1])
        second.plot([0, 10], [0, 20])
        second.set_ylim(top=15)
        first.axline((0, 0), slope=1)

    layout = canvas.get_plotly_fig().layout
    _assert_same_line(layout.shapes[0], layout.xaxis, layout.yaxis, references[0])
    if share:
        assert layout.xaxis2.range == layout.xaxis.range
    else:
        assert layout.xaxis2.range is None


def test_a_line_of_a_layer_that_is_not_drawn_sets_no_range():
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [0, 1], layer=0)
    ax.axline((0, 0), slope=1, layer=1)

    layout = canvas.get_plotly_fig(layers=[0]).layout
    assert (layout.shapes, layout.xaxis.range) == ((), None)


@pytest.mark.parametrize("equal", ["equal", "scaled", "aspect"])
def test_equal_scales_keep_the_range_at_the_ends_of_the_line(equal):
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [0, 3])
    ax.set_aspect("equal") if equal == "aspect" else ax.axis(equal)
    assert canvas.get_plotly_fig().layout.xaxis.constrain is None
    ax.axline((0, 0), slope=1)

    layout = canvas.get_plotly_fig().layout
    assert layout.yaxis.scaleanchor == "x"
    assert (layout.xaxis.constrain, layout.yaxis.constrain) == ("domain", "domain")


@pytest.mark.parametrize("slope", [0, 1])
def test_a_labelled_line_is_in_the_legend(slope):
    canvas, ax = Canvas.subplots()
    ax.axline((0, 0), slope=slope, color="red", label="line")
    ax.axline((0, 1), slope=slope)
    ax.set_legend(True)

    (trace,) = canvas.get_plotly_fig().data
    assert (trace.name, trace.line.color, trace.showlegend) == ("line", "red", True)


def test_drawing_leaves_no_matplotlib_figure():
    canvas, ax = Canvas.subplots()
    ax.axline((0, 0), slope=1)
    before = plt.get_fignums()
    canvas.get_plotly_fig()

    assert plt.get_fignums() == before


def test_a_canvas_matplotlib_cannot_draw_needs_its_limits():
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [0, 1], color="rgb(0,128,0)")
    ax.axline((0, 0), slope=1)
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="set both limits"):
        canvas.get_plotly_fig()
    assert plt.get_fignums() == before

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    assert canvas.get_plotly_fig().layout.shapes[0].x1 == 1


def test_a_sloped_line_on_a_date_axis_is_refused():
    canvas, ax = Canvas.subplots()
    ax.plot([datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)], [0, 2])
    ax.axline((0, 0), slope=1)

    with pytest.raises(NotImplementedError, match="date axis"):
        canvas.get_plotly_fig()


def test_dates_in_another_cell_do_not_matter():
    canvas, (first, second) = Canvas.subplots(ncols=2)
    first.plot([0, 1], [0, 1])
    first.axline((0, 0), slope=1)
    second.plot([datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)], [0, 2])

    layout = canvas.get_plotly_fig().layout
    assert layout.shapes[0].x0 == layout.xaxis.range[0]
    assert layout.xaxis2.range is None


def test_a_line_over_categories():
    canvas, ax = Canvas.subplots()
    ax.bar(["a", "b", "c"], [1, 2, 3])
    ax.axline((0, 1), slope=1)

    layout = canvas.get_plotly_fig().layout
    shape = layout.shapes[0]
    assert shape.y0 - shape.x0 == pytest.approx(1)
    assert layout.xaxis.range[0] < 0 < 2 < layout.xaxis.range[1]
