"""Box, violin and event plots read their data as Matplotlib does."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

DATA = {
    "flat list": [1, 2, 4, 9],
    "1D array": np.array([1.0, 2.0, 4.0, 9.0]),
    "2D array": np.arange(12.0).reshape(4, 3) ** 2,
    "unequal lists": [[1, 2, 3, 20], [4, 5], [6]],
    "list of arrays": [np.arange(5), np.arange(7) ** 2],
    "constant": [2.0, 2.0, 2.0],
}


@pytest.fixture
def axes():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def _plotly(draw, **subplot):
    canvas = Canvas()
    draw(canvas.add_subplot(**subplot))
    return canvas.get_plotly_fig()


def _boxes(fig, across="x"):
    """Place, quartiles, median and whiskers of each box."""
    return [
        [*trace[across], *trace.q1, *trace.median, *trace.q3]
        + [*trace.lowerfence, *trace.upperfence]
        for trace in fig.data
    ]


def _matplotlib_boxes(drawn, across=0):
    along = 1 - across
    boxes = []
    for i, (box, median) in enumerate(zip(drawn["boxes"], drawn["medians"])):
        low, high = drawn["whiskers"][2 * i : 2 * i + 2]
        edges = box.get_xydata()[:, along]
        middle = median.get_xydata()
        boxes.append(
            [middle[:, across].mean(), edges.min(), middle[0, along], edges.max()]
            + [low.get_xydata()[1, along], high.get_xydata()[1, along]]
        )
    return boxes


# --- boxplot ----------------------------------------------------------------------


@pytest.mark.parametrize("data", DATA.values(), ids=DATA)
def test_boxes_are_those_of_matplotlib(axes, data):
    fig = _plotly(lambda ax: ax.boxplot(data))

    drawn = axes.boxplot(data)
    np.testing.assert_allclose(_boxes(fig), _matplotlib_boxes(drawn))
    widths = [np.ptp(box.get_xydata()[:, 0]) for box in drawn["boxes"]]
    np.testing.assert_allclose([trace.width for trace in fig.data], widths)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"positions": [0, 3, 7]},
        {"whis": 0.5},
        {"whis": (0, 100)},
        {"widths": [0.1, 0.2, 0.3], "positions": [1, 2, 4]},
    ],
    ids=["positions", "whis", "percentiles", "widths"],
)
def test_box_options_act_as_in_matplotlib(axes, kwargs):
    data = DATA["unequal lists"]
    fig = _plotly(lambda ax: ax.boxplot(data, **kwargs))

    drawn = axes.boxplot(data, **kwargs)
    np.testing.assert_allclose(_boxes(fig), _matplotlib_boxes(drawn))
    widths = [np.ptp(box.get_xydata()[:, 0]) for box in drawn["boxes"]]
    np.testing.assert_allclose([trace.width for trace in fig.data], widths)


@pytest.mark.parametrize("kwargs", [{"vert": False}, {"orientation": "horizontal"}])
def test_horizontal_boxes(axes, kwargs):
    data = DATA["unequal lists"]
    fig = _plotly(lambda ax: ax.boxplot(data, **kwargs))

    drawn = axes.boxplot(data, orientation="horizontal")
    np.testing.assert_allclose(_boxes(fig, "y"), _matplotlib_boxes(drawn, across=1))
    assert {trace.orientation for trace in fig.data} == {"h"}
    assert fig.layout.yaxis.ticktext == ("1", "2", "3")


def test_fliers_and_mean(axes):
    data = [1, 2, 3, 4, 50, -40]
    (box,) = _plotly(lambda ax: ax.boxplot(data, showmeans=True)).data
    drawn = axes.boxplot(data, showmeans=True)

    assert sorted(box.y[0]) == sorted(drawn["fliers"][0].get_ydata()) == [-40, 50]
    assert box.boxpoints == "all"
    np.testing.assert_allclose(box.mean, drawn["means"][0].get_ydata())

    (box,) = _plotly(lambda ax: ax.boxplot(data, showfliers=False)).data
    assert box.boxpoints is False and box.y is None


def test_an_empty_dataset_has_no_box_and_keeps_its_place():
    fig = _plotly(lambda ax: ax.boxplot([[1, 2], [], [3, 4]]))

    assert [trace.x[0] for trace in fig.data] == [1, 3]
    assert fig.layout.xaxis.tickvals == (1, 2, 3)


def test_box_labels_name_the_ticks_unless_the_user_sets_them():
    def draw(ax):
        ax.boxplot([[1, 2], [3, 4]], tick_labels=["a", "b"])

    axis = _plotly(draw).layout.xaxis
    assert (axis.tickvals, axis.ticktext) == ((1, 2), ("a", "b"))

    def draw_with_ticks(ax):
        draw(ax)
        ax.set_xticks([0, 5])

    assert _plotly(draw_with_ticks).layout.xaxis.tickvals == (0, 5)


@pytest.mark.parametrize("kwargs", [{"positions": [1]}, {"tick_labels": ["a"]}])
def test_wrong_number_of_places_or_labels(kwargs):
    with pytest.raises(ValueError, match="1 .* for 2"):
        _plotly(lambda ax: ax.boxplot([[1, 2], [3, 4]], **kwargs))


def test_boxes_take_the_scale_of_the_axis():
    (box,) = _plotly(lambda ax: ax.boxplot([1, 2, 3]), yscale=10.0, yshift=1.0).data

    assert (box.median[0], box.lowerfence[0], box.upperfence[0]) == (30, 20, 40)


@pytest.mark.parametrize("name", ["boxplot", "violinplot"])
def test_horizontal_plots_take_the_scale_of_each_axis(name):
    def draw(ax):
        getattr(ax, name)([1, 2, 3], orientation="horizontal")

    (trace,) = _plotly(draw, xscale=10.0, yscale=100.0).data
    values = trace.median if name == "boxplot" else trace.x
    assert np.median(values) == 20
    assert set(trace.y) == {100}


# --- violinplot -------------------------------------------------------------------


@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize("data", DATA.values(), ids=DATA)
def test_violins_are_where_matplotlib_draws_them(axes, data, horizontal):
    kwargs = {"orientation": "horizontal"} if horizontal else {}
    fig = _plotly(lambda ax: ax.violinplot(data, showmedians=True, **kwargs))

    drawn = axes.violinplot(data, showmedians=True, **kwargs)
    along, across = ("x", "y") if horizontal else ("y", "x")
    lines = [
        line[:, 0 if horizontal else 1] for line in drawn["cmedians"].get_segments()
    ]
    assert [np.median(trace[along]) for trace in fig.data] == [x[0] for x in lines]
    assert [set(trace[across]) for trace in fig.data] == [
        {i + 1} for i in range(len(lines))
    ]
    assert {trace.width for trace in fig.data} == {0.5}


def test_violins_have_the_shape_of_matplotlib(axes):
    data = [1.0, 2.0, 2.5, 4.0, 9.0]
    (violin,) = _plotly(lambda ax: ax.violinplot(data)).data
    vertices = axes.violinplot(data)["bodies"][0].get_paths()[0].vertices

    # Plotly's rule: a Gaussian kernel, cut at the ends of the data
    heights = vertices[:, 1]
    kernels = np.exp(-0.5 * ((heights[:, None] - data) / violin.bandwidth) ** 2)
    density = kernels.sum(axis=1)
    np.testing.assert_allclose(
        np.abs(vertices[:, 0] - 1), 0.25 * density / density.max(), atol=1e-3
    )
    assert violin.spanmode == "hard"


def test_an_empty_dataset_has_no_violin():
    fig = _plotly(lambda ax: ax.violinplot([[1, 2], [], [3, 4]]))

    assert [trace.x[0] for trace in fig.data] == [1, 3]


# --- eventplot --------------------------------------------------------------------


@pytest.mark.parametrize(
    "positions, kwargs",
    [
        ([1, 2, 5], {}),
        (np.array([[1.0, 2.0], [3.0, 4.0]]), {}),
        ([[1, 2, 5], [3]], {}),
        ([[1, 2], []], {}),
        ([], {}),
        ([[1, 2], [3]], {"lineoffsets": [2, 5], "linelengths": [0.5, 2]}),
        ([[1, 2], [3]], {"orientation": "vertical"}),
    ],
)
def test_events_are_those_of_matplotlib(axes, positions, kwargs):
    fig = _plotly(lambda ax: ax.eventplot(positions, **kwargs))

    drawn = [
        segment.tolist()
        for row in axes.eventplot(positions, **kwargs)
        for segment in row.get_segments()
    ]
    assert [[[s.x0, s.y0], [s.x1, s.y1]] for s in fig.layout.shapes] == drawn


def test_event_rows_keep_their_styles():
    fig = _plotly(
        lambda ax: ax.eventplot(
            [[1], [2]], colors=["red", "blue"], linewidths=[1, 3], linestyles="--"
        )
    )

    lines = [shape.line for shape in fig.layout.shapes]
    assert [line.color for line in lines] == ["rgba(255,0,0,1.0)", "rgba(0,0,255,1.0)"]
    assert [line.width for line in lines] == [1, 3]
    assert all("px" in line.dash for line in lines)


def test_manage_ticks_false_leaves_the_ticks_alone():
    fig = _plotly(lambda ax: ax.boxplot([[1, 2], [3, 4]], manage_ticks=False))

    assert fig.layout.xaxis.tickvals is None
