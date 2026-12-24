"""A histogram has the same bars in Plotly as in Matplotlib."""

import datetime

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.dates import date2num  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

X = [1, 2, 2, 5, 5.5, 3, 9]  # 9 is the last edge
SEVERAL = [[1, 2, 2, 5], [3, 4], [2, 2, 2, 6, 6]]
ORIENTATIONS = ["vertical", "horizontal"]
BINS = {
    "number": 7,
    "even": [1, 3, 5, 7, 9],
    "unequal": [1, 2, 3, 9],
    "name": "auto",
}
OPTIONS = {
    "nothing": {},
    "range": {"range": (0, 6)},
    "density": {"density": True},
    "cumulative": {"cumulative": True},
    "from above": {"cumulative": -1, "density": True},
    "bottom": {"bottom": 2},
    "rwidth": {"rwidth": 0.5},
    "left": {"align": "left"},
    "right": {"align": "right"},
}


def _plotly(draw, **settings):
    canvas, ax = Canvas.subplots()
    draw(ax)
    ax.set_legend(True)
    ax.set(**settings)
    return canvas.get_plotly_fig()


def _days(values):
    """Dates as Matplotlib's day numbers; numbers stay."""
    if isinstance(values[0], datetime.date):
        return date2num(values), 86_400_000
    return np.asarray(values, dtype=float), 1


def _rectangles(trace):
    """Left, right, bottom and top of the bars of a trace."""
    lies = trace.orientation == "h"
    centers, lengths = (trace.y, trace.x) if lies else (trace.x, trace.y)
    centers, unit = _days(centers)
    start = centers + np.asarray(trace.offset) / unit
    base = np.zeros(len(lengths)) if trace.base is None else np.array(trace.base, float)
    sides = [start, start + np.asarray(trace.width) / unit, base, base + lengths]
    return np.array(sides[2:] + sides[:2] if lies else sides).T


def _drawn(draw):
    """The bars or outlines of Matplotlib, one entry per dataset."""
    tops, _, patches = draw(Figure().subplots())
    return [patches] if np.ndim(tops) == 1 else list(patches)


def _boxes(bars):
    return np.array([bar.get_bbox().get_points().T.ravel() for bar in bars])


def _same_bars(draw):
    traces, drawn = _plotly(draw).data, _drawn(draw)
    assert len(traces) == len(drawn)
    for trace, bars in zip(traces, drawn, strict=True):
        assert trace.type == "bar"
        np.testing.assert_allclose(_rectangles(trace), _boxes(bars), atol=1e-7)


# --- bins ---------------------------------------------------------------------------


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("bins", BINS)
def test_one_dataset(bins, option, orientation):
    options = dict(bins=BINS[bins], orientation=orientation, **OPTIONS[option])
    _same_bars(lambda ax: ax.hist(X, **options))
    weights = np.arange(len(X)) - 1.5  # some bars hang below 0
    if bins != "name":
        _same_bars(lambda ax: ax.hist(X, weights=weights, **options))


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("bins", BINS)
def test_several_datasets(bins, option, stacked, orientation):
    if stacked and option == "bottom":
        pytest.skip("Matplotlib takes no single bottom for a stack")
    _same_bars(
        lambda ax: ax.hist(
            SEVERAL,
            bins=BINS[bins],
            stacked=stacked,
            orientation=orientation,
            **OPTIONS[option],
        )
    )


@pytest.mark.parametrize(
    "data",
    [
        [[1, 2, 3], [2, 2, 2]],  # two datasets
        np.array([[1, 2, 3], [2, 2, 2]]),  # three, one per column
        ([1, 2, 3], np.array([2, 2])),
        [[1, 2, 3]],
        [],
        [1, np.nan, 4],
    ],
    ids=["lists", "array", "tuple", "one in a list", "empty", "nan"],
)
def test_the_shape_of_the_data(data):
    def draw(ax):
        return ax.hist(data, bins=4)

    _same_bars(draw)
    canvas, ax = Canvas.subplots()
    draw(ax)
    _, axes = canvas.get_matplotlib_figaxs()
    drawn = [box for bars in _drawn(draw) for box in _boxes(bars)]
    np.testing.assert_allclose(_boxes(axes[0][0].patches), drawn)


def test_the_data_are_copied():
    values = [np.array([1.0, 2.0]), np.array([3.0])]
    canvas, ax = Canvas.subplots()
    ax.hist(values, bins=[0, 2, 4])
    values[0][:] = 3
    assert list(canvas.get_plotly_fig().data[0].y) == [1, 1]


# --- outlines -----------------------------------------------------------------------


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("option", ["nothing", "density", "bottom", "left", "right"])
@pytest.mark.parametrize("histtype", ["step", "stepfilled"])
@pytest.mark.parametrize("data", [X, SEVERAL], ids=["one", "several"])
def test_outlines(data, histtype, option, orientation):
    options = dict(histtype=histtype, orientation=orientation, **OPTIONS[option])

    def draw(ax):
        return ax.hist(data, bins=4, **options)

    axes = Figure().subplots()
    draw(axes)
    # in the order they are drawn, as each one covers the one before
    for trace, polygon in zip(_plotly(draw).data, axes.patches, strict=True):
        assert (trace.fill == "toself") == polygon.get_fill()
        np.testing.assert_allclose(np.array([trace.x, trace.y]).T, polygon.get_xy())


def test_the_style_of_outlines():
    def draw(**kwargs):
        (trace,) = _plotly(lambda ax: ax.hist(X, **kwargs)).data
        return trace

    line = draw(histtype="step", color="red", linestyle="--", linewidth=3).line
    assert (line.color, line.dash, line.width) == ("red", "dash", 3)
    line = draw(histtype="step", color="red", edgecolor="blue").line
    assert (line.color, line.width) == ("blue", 1)
    area = draw(histtype="stepfilled", color="red")
    assert (area.fillcolor, area.line.width) == ("red", 0)
    area = draw(histtype="stepfilled", color="red", facecolor="lime", edgecolor="blue")
    assert (area.fillcolor, area.line.color, area.line.width) == ("lime", "blue", 1)
    assert draw(histtype="step", fill=True, color="red").fill == "toself"
    assert draw(histtype="stepfilled", fill=False, color="red").fill is None


# --- colors and labels --------------------------------------------------------------


@pytest.mark.parametrize("histtype", ["bar", "step"])
def test_colors_and_edges_of_several_datasets(histtype):
    colors = ["red", "lime", "blue"]
    traces = _plotly(
        lambda ax: ax.hist(SEVERAL, histtype=histtype, color=colors, alpha=0.5)
    ).data
    if histtype == "step":
        traces = traces[::-1]  # the first dataset is on top
    parts = [trace.marker if histtype == "bar" else trace.line for trace in traces]
    assert [part.color for part in parts] == colors
    assert {trace.opacity for trace in traces} == {0.5}
    traces = _plotly(
        lambda ax: ax.hist(SEVERAL, edgecolor=colors, linewidth=[1, 2, 3])
    ).data
    edges = [trace.marker.line for trace in traces]
    assert [(edge.color, edge.width) for edge in edges] == list(zip(colors, [1, 2, 3]))


def test_bars_without_an_edge_have_no_line():
    (trace,) = _plotly(lambda ax: ax.hist(X, color="red", linewidth=2)).data
    assert trace.marker.line.width == 0  # not the line of Plotly's template


@pytest.mark.parametrize("histtype", ["bar", "stepfilled"])
@pytest.mark.parametrize(
    ("label", "names"),
    [
        (None, ["", "", ""]),
        ("a", ["a", "", ""]),
        (["a", "b", "c"], ["a", "b", "c"]),
        ([1, 2], ["1", "2", ""]),
    ],
)
def test_one_legend_entry_per_label(histtype, label, names):
    traces = _plotly(lambda ax: ax.hist(SEVERAL, histtype=histtype, label=label)).data
    if histtype == "stepfilled":
        traces = traces[::-1]  # the first dataset is on top
    assert [trace.name for trace in traces] == names
    assert [trace.showlegend for trace in traces] == [bool(name) for name in names]


# --- axes ---------------------------------------------------------------------------

ZONE = datetime.timezone(datetime.timedelta(hours=5))
DATES = {
    "dates": [datetime.date(2026, 1, day) for day in (1, 2, 2, 7)],
    "times": [datetime.datetime(2026, 1, 1, hour) for hour in (1, 2, 2, 7)],
    "numpy": np.array(["2026-01-01", "2026-01-05"], dtype="datetime64[D]"),
}


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("kind", DATES)
def test_dates(kind, orientation):
    def draw(ax):
        return ax.hist(DATES[kind], bins=5, orientation=orientation)

    fig = _plotly(draw)
    _same_bars(draw)
    _same_bars(lambda ax: ax.hist([DATES[kind], DATES[kind][:1]], bins=3))
    axis = fig.layout.xaxis if orientation == "vertical" else fig.layout.yaxis
    assert axis.type in (None, "date")
    outline = _plotly(lambda ax: ax.hist(DATES[kind], bins=5, histtype="step")).data[0]
    assert isinstance(outline.x[0], datetime.datetime)


def test_dates_in_a_time_zone_keep_their_own_time():
    times = [datetime.datetime(2026, 1, 1, hour, tzinfo=ZONE) for hour in (2, 4)]
    (trace,) = _plotly(lambda ax: ax.hist(times, bins=2)).data
    assert trace.x[0] == datetime.datetime(2026, 1, 1, 2, 30)


def test_names_are_the_ticks():
    def draw(ax):
        ax.hist(["b", "a", "b"], bins=2)
        ax.hist(["c", "a"], bins=[0, 1, 2])

    fig = _plotly(draw)
    assert list(fig.layout.xaxis.tickvals) == [0, 1, 2]
    assert list(fig.layout.xaxis.ticktext) == ["b", "a", "c"]
    assert [list(trace.y) for trace in fig.data] == [[2, 1], [0, 2]]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_names_of_a_histogram_and_a_bar_plot_are_refused(orientation):
    canvas, ax = Canvas.subplots()
    ax.hist(["b", "a"], orientation=orientation)
    bar = ax.bar if orientation == "vertical" else ax.barh
    bar(["a", "b"], [1, 2])
    with pytest.raises(NotImplementedError, match="histogram of names"):
        canvas.get_plotly_fig()
    (trace,) = canvas.plot_plotly(allow_unsupported=True).data
    assert (trace.x if orientation == "vertical" else trace.y)[0] == "a"


def test_bars_of_other_plots_are_not_moved():
    fig = _plotly(lambda ax: (ax.bar([1, 2], [3, 4]), ax.hist(X), ax.hist(X)))
    bar, *histograms = fig.data
    assert fig.layout.barmode is None
    assert bar.offset is None  # alone in its group
    assert all(trace.offset is not None for trace in histograms)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("histtype", ["bar", "step"])
def test_log_is_the_scale_of_the_counts(histtype, orientation):
    canvas, ax = Canvas.subplots()
    ax.hist(X, log=True, histtype=histtype, orientation=orientation)
    layout = canvas.get_plotly_fig().layout
    _, axes = canvas.get_matplotlib_figaxs()
    types = [layout.xaxis.type or "linear", layout.yaxis.type or "linear"]
    assert types == [axes[0][0].get_xscale(), axes[0][0].get_yscale()]
    assert sorted(types) == ["linear", "log"]


def test_a_log_axis_for_the_counts():
    def draw(ax):
        ax.hist([[1, 1, 1], [1, 2, 2]], bins=[0, 1.5, 3, 4], stacked=True)
        ax.hist([1, 1, 3], bins=[0, 2, 4], histtype="step")

    lowest, stacked, outline = _plotly(draw, yscale="log").data
    assert lowest.base is None  # Plotly begins at the end of the axis
    assert list(lowest.y) == [3, 0, 0]
    # nothing lies below the other two, and the last one is empty
    np.testing.assert_allclose(np.array(stacked.base, float), [3, 0.2, 0.2])
    np.testing.assert_allclose(stacked.y, [1, 1.8, 0])
    np.testing.assert_allclose(outline.y, [0.1, 2, 2, 1, 1, 0.1])


@pytest.mark.parametrize("histtype", ["bar", "step"])
def test_a_first_bin_at_zero_on_a_log_axis(histtype):
    def draw(ax):
        ax.hist([0, 5, 50], bins=[0, 10, 100], histtype=histtype)

    (trace,) = _plotly(draw, xscale="log").data
    if histtype == "bar":
        np.testing.assert_allclose(_rectangles(trace)[:, :2], [[1, 10], [10, 100]])
    else:
        assert min(trace.x) == 1


@pytest.mark.parametrize("scaled", ["x", "y"])
def test_symlog_axes(scaled):
    def draw(ax):
        ax.hist([-9, 0, 99], bins=[-9, 0, 99], bottom=9)

    (trace,) = _plotly(draw, **{f"{scaled}scale": "symlog"}).data
    left, right, low, high = _rectangles(trace).T
    if scaled == "x":
        np.testing.assert_allclose([left, right], [[-1, 0], [0, 2]], atol=1e-12)
    else:
        np.testing.assert_allclose([low, high], [[1, 1], np.log10([11, 12])])
