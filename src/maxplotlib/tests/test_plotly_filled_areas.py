"""Filled areas have the same corners in Plotly as in Matplotlib."""

import datetime

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.dates import date2num  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

X = np.array([0.0, 1, 2, 3, 4, 5])
UP = np.array([1.0, 2, 3, 2, 1, 4])
DOWN = np.array([2.0, 1, 1, 3, 2, 2])
BETWEEN = ["fill_between", "fill_betweenx"]
PARTS = {
    "nothing": {},
    "one part": {"where": [True, True, True, False, False, False]},
    "two parts": {"where": UP > DOWN},
    "a lone point": {"where": [True, True, False, True, False, False]},
    "interpolate": {"where": UP > DOWN, "interpolate": True},
    "pre": {"step": "pre"},
    "post": {"step": "post"},
    "mid": {"step": "mid"},
    "steps in parts": {"step": "mid", "where": UP > DOWN},
}
DAYS = [datetime.date(2026, 1, day) for day in (1, 2, 3, 5, 8, 9)]
ZONE = datetime.timezone(datetime.timedelta(hours=5))


def _plotly(draw, **settings):
    canvas, ax = Canvas.subplots()
    draw(ax)
    ax.set_legend(True)
    ax.set(**settings)
    return canvas.get_plotly_fig()


def _numbers(values):
    return [
        np.nan
        if value is None
        else date2num(value)
        if isinstance(value, datetime.date)
        else value
        for value in values
    ]


def _regions(trace):
    """The corners between the gaps of a trace."""
    points = np.array([_numbers(trace.x), _numbers(trace.y)], dtype=float).T
    gaps = np.flatnonzero(np.isnan(points).any(axis=1))
    return [
        part[~np.isnan(part).any(axis=1)]
        for part in np.split(points, gaps)
        if len(part)
    ]


def _same_corners(draw):
    (trace,) = _plotly(draw).data
    paths = draw(Figure().subplots()).get_paths()
    for region, path in zip(_regions(trace), paths, strict=True):
        np.testing.assert_allclose(region, path.vertices)


# --- fill_between and fill_betweenx ---------------------------------------------------


@pytest.mark.parametrize("method", BETWEEN)
@pytest.mark.parametrize("other", [0, 1.5, DOWN], ids=["0", "1.5", "array"])
@pytest.mark.parametrize("options", PARTS)
def test_corners(options, other, method):
    _same_corners(lambda ax: getattr(ax, method)(X, UP, other, **PARTS[options]))
    _same_corners(lambda ax: getattr(ax, method)(X, other, UP, **PARTS[options]))


@pytest.mark.parametrize("method", BETWEEN)
def test_missing_values_split_the_area(method):
    values = np.where(X == 2, np.nan, UP)
    _same_corners(lambda ax: getattr(ax, method)(X, values))


@pytest.mark.parametrize("method", BETWEEN)
def test_an_area_that_is_nowhere_is_not_drawn(method):
    assert not _plotly(lambda ax: getattr(ax, method)(X, UP, where=X > 9)).data


@pytest.mark.parametrize("method", BETWEEN)
def test_parts_have_one_color_and_one_legend_entry(method):
    def draw(ax, **style):
        getattr(ax, method)(X, UP, DOWN, where=UP > DOWN, label="a", **style)

    (trace,) = _plotly(draw).data
    assert (trace.name, trace.showlegend) == ("a", True)
    traces = _plotly(lambda ax: draw(ax, facecolor=["red", "blue"])).data
    assert [trace.fillcolor for trace in traces] == ["red", "blue"]
    assert [trace.showlegend for trace in traces] == [True, False]
    assert {trace.legendgroup for trace in traces} == {"a"}


@pytest.mark.parametrize("method", BETWEEN)
@pytest.mark.parametrize("options", ["nothing", "two parts", "mid"])
@pytest.mark.parametrize(
    "days",
    [
        DAYS,
        np.array(DAYS, dtype="datetime64[D]"),
        [datetime.datetime(2026, 1, 1, hour) for hour in range(6)],
    ],
    ids=["dates", "numpy", "times"],
)
def test_dates(days, options, method):
    _same_corners(lambda ax: getattr(ax, method)(days, UP, **PARTS[options]))


def test_dates_in_a_time_zone_keep_their_own_time():
    times = [datetime.datetime(2026, 1, 1, hour, tzinfo=ZONE) for hour in (2, 4)]
    (trace,) = _plotly(lambda ax: ax.fill_between(times, [1, 2])).data
    assert trace.x[0] == datetime.datetime(2026, 1, 1, 2)


def test_names():
    (trace,) = _plotly(lambda ax: ax.fill_between(["b", "a"], [1, 2])).data
    assert list(trace.x) == ["b", "b", "a", "a", "a", "b", "b"]

    canvas, ax = Canvas.subplots()
    ax.fill_between(["b", "a"], [1, 2], step="mid")
    with pytest.raises(NotImplementedError, match="between two names"):
        canvas.get_plotly_fig()
    assert not canvas.plot_plotly(allow_unsupported=True).data


@pytest.mark.parametrize("method", BETWEEN)
def test_an_area_down_to_zero_on_a_log_axis(method):
    scale = "yscale" if method == "fill_between" else "xscale"
    (trace,) = _plotly(
        lambda ax: getattr(ax, method)(X + 1, UP * 10, where=UP > DOWN),
        **{scale: "log"},
    ).data
    values = trace.y if method == "fill_between" else trace.x
    assert np.nanmin(values) == 2  # a tenth of the lowest value
    assert np.isnan(values).sum() == 1  # still two parts


def test_a_symlog_axis():
    (trace,) = _plotly(
        lambda ax: ax.fill_between([0, 1], [9, 99]), yscale="symlog"
    ).data
    np.testing.assert_allclose(trace.y, [0, 1, 2, 0, 0, 0, 0])


# --- fill -----------------------------------------------------------------------------

TRIANGLE = ([0, 1, 1], [0, 1, 0])
OTHER = ([2, 3, 3], [0, 2, 0])


@pytest.mark.parametrize(
    "args",
    [
        TRIANGLE,
        (*TRIANGLE, "r"),
        (*TRIANGLE, *OTHER),
        (*TRIANGLE, "r", *OTHER, "b"),
        (*TRIANGLE, *OTHER, "b"),
        ([1, 3, 2],),
        ([1, 3, 2], "g"),
        (np.array([[0, 2], [1, 3], [1, 3]]), np.array([[0, 0], [1, 2], [0, 0]])),
        (DAYS[:3], [0, 1, 0]),
        ([0, 1, np.nan, 2, 3, 3], [0, 1, 1, 0, 1, 0]),
    ],
    ids=[
        "one",
        "red",
        "two",
        "colors",
        "last",
        "y",
        "y, green",
        "columns",
        "dates",
        "gap",
    ],
)
def test_polygons(args):
    def draw(ax):
        return ax.fill(*args)

    for trace, polygon in zip(
        _plotly(draw).data, draw(Figure().subplots()), strict=True
    ):
        corners = np.array([_numbers(trace.x), _numbers(trace.y)], dtype=float).T
        np.testing.assert_allclose(corners, polygon.get_xy())


def _faces(*args, **kwargs):
    return [t.fillcolor for t in _plotly(lambda ax: ax.fill(*args, **kwargs)).data]


def test_the_colors_of_polygons():
    from maxplotlib.subfigure.plotly_styles import plotly_color

    red, blue = map(plotly_color, "rb")
    assert _faces(*TRIANGLE, "r", *OTHER, "b") == [red, blue]
    assert _faces(*TRIANGLE, *OTHER, "b") == [None, blue]
    assert _faces(*TRIANGLE, "r--") == [red]
    # the names go before the letter
    assert _faces(*TRIANGLE, "r", facecolor="lime") == ["lime"]
    assert _faces(*TRIANGLE, "r", color="lime") == ["lime"]
    assert _faces(*TRIANGLE, "r", edgecolor="lime") == [red]


def test_polygons_have_one_legend_entry():
    traces = _plotly(lambda ax: ax.fill(*TRIANGLE, *OTHER, label="a")).data
    assert [trace.showlegend for trace in traces] == [True, False]
    assert {trace.legendgroup for trace in traces} == {"a"}
