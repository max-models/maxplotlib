"""``errorbar`` has the line, the markers and the ends of the error bars of Matplotlib."""

import base64
import datetime
import json

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.markers import (  # noqa: E402
    CARETDOWNBASE,
    CARETLEFTBASE,
    CARETRIGHTBASE,
    CARETUPBASE,
)

from maxplotlib import Canvas  # noqa: E402
from maxplotlib.utils.plot_format import draws_no_line  # noqa: E402

X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
Y = np.array([2.0, 4.0, 3.0, 5.0, 4.0])
ROWS = [[0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.4, 0.3, 0.2, 0.1]]
SOME = [True, False, False, True, False]
ARROWS = {
    CARETUPBASE: "triangle-up",
    CARETDOWNBASE: "triangle-down",
    CARETLEFTBASE: "triangle-left",
    CARETRIGHTBASE: "triangle-right",
}
FORMATS = ["", "o", "s--", "ro", "C1^:", "k", "-", "none", "None", "x"]
OPTIONS = {
    "a step": dict(errorevery=2),
    "a start and a step": dict(errorevery=(1, 3)),
    "a slice": dict(errorevery=slice(1, 4)),
    "a mask": dict(errorevery=SOME),
    "lower limits": dict(lolims=True),
    "upper limits": dict(uplims=SOME),
    "both limits": dict(lolims=SOME, uplims=[False, True, False, True, False]),
    "limits along x": dict(xlolims=SOME, xuplims=[not some for some in SOME]),
    "limits at every other point": dict(uplims=True, xlolims=True, errorevery=2),
    "limits with caps": dict(lolims=True, capsize=4),
    "two rows": dict(yerr=ROWS, lolims=SOME),
    "missing errors": dict(yerr=[0.1, np.nan, 0.3, 0.4, np.nan], uplims=SOME),
}


def _errorbar(ax, **kwargs):
    return ax.errorbar(X, Y, **{"yerr": 0.5, "xerr": 0.2, **kwargs})


def _plotly(settings=None, **kwargs):
    canvas = Canvas()
    ax = canvas.add_subplot(**(settings or {}))
    _errorbar(ax, **kwargs)
    return canvas.get_plotly_fig()


def _matplotlib(**kwargs):
    return _errorbar(Figure().subplots(), **kwargs)


def _sorted(rows):
    return np.array(sorted(np.round(row, 9).tolist() for row in rows))


def _plotly_segments(trace, axis):
    """The ends of each error bar along ``axis``: across, lower, upper."""
    across, along = (trace.y, trace.x) if axis == "x" else (trace.x, trace.y)
    bars = trace[f"error_{axis}"]
    lower = bars.array if bars.arrayminus is None else bars.arrayminus
    # Plotly draws a bar with one missing side, with 0 for that side
    np.testing.assert_array_equal(np.isnan(lower), np.isnan(bars.array))
    rows = np.transpose([across, along - lower, along + bars.array])
    return _sorted(rows[np.isfinite(rows).all(axis=1)])


def _matplotlib_segments(container, axis):
    bars = container.lines[2][0 if axis == "x" else 1]
    own = 0 if axis == "x" else 1
    paths = [path.vertices for path in bars.get_paths()]
    return _sorted(
        [path[0, 1 - own], *path[:, own]] for path in paths if np.isfinite(path).all()
    )


def _plotly_arrows(traces):
    found = [(t.marker.symbol, x, y) for t in traces for x, y in zip(t.x, t.y)]
    return sorted(arrow for arrow in found if np.isfinite(arrow[1:]).all())


def _matplotlib_arrows(container):
    return sorted(
        (ARROWS[line.get_marker()], x, y)
        for line in container.lines[1]
        if line.get_marker() in ARROWS
        for x, y in zip(*line.get_data(), strict=True)
        if np.isfinite([x, y]).all()
    )


def _assert_same_arrows(traces, container):
    found, expected = _plotly_arrows(traces), _matplotlib_arrows(container)
    assert [arrow[0] for arrow in found] == [arrow[0] for arrow in expected]
    places = [np.array([arrow[1:] for arrow in arrows]) for arrows in (found, expected)]
    np.testing.assert_allclose(*places)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"color": "lime"},
        {"marker": "D"},
        {"marker": None, "linestyle": None, "color": None},
        {"linestyle": ":"},
        {"ecolor": "blue"},
    ],
    ids=str,
)
@pytest.mark.filterwarnings("ignore:.*redundantly defined")
def test_the_format_gives_the_line_and_the_markers(fmt, kwargs):
    (trace,) = _plotly(fmt=fmt, **kwargs).data
    container = _matplotlib(fmt=fmt, **kwargs)
    line, _, (bars, _) = container.lines
    if line is None:
        assert trace.mode == "none"
        assert trace.marker.symbol is None
    else:
        has_line = not draws_no_line(line.get_linestyle())
        has_marker = not draws_no_line(line.get_marker())
        parts = ["lines"] * has_line + ["markers"] * has_marker
        assert trace.mode == "+".join(parts)
        (same,) = _plotly(marker=line.get_marker(), linestyle=line.get_linestyle()).data
        assert trace.marker.symbol == same.marker.symbol
        if has_line:
            assert trace.line.dash == same.line.dash
    given = (
        line is None
        or kwargs.get("color")
        or kwargs.get("ecolor")
        or set(fmt) & set("rk1")
    )
    if given:
        assert to_hex(trace.error_y.color) == to_hex(bars.get_color()[0])
        assert to_hex(trace.error_x.color) == to_hex(bars.get_color()[0])
    else:
        assert trace.error_y.color is None  # that of the trace, the next of Plotly


@pytest.mark.parametrize("name", OPTIONS)
def test_the_bars_and_arrows_end_where_matplotlib_ends_them(name):
    trace, *arrows = _plotly(**OPTIONS[name]).data
    container = _matplotlib(**OPTIONS[name])
    for axis in ("x", "y"):
        np.testing.assert_allclose(
            _plotly_segments(trace, axis), _matplotlib_segments(container, axis)
        )
    _assert_same_arrows(arrows, container)
    has_limits = "limits" in name or name in ("two rows", "missing errors")
    assert bool(arrows) == has_limits


@pytest.mark.parametrize("missing", [0, 1])
def test_a_bar_with_one_missing_side_is_not_drawn(missing):
    rows = np.array(ROWS)
    rows[missing, 2] = np.nan
    (trace,) = _plotly(yerr=rows).data
    segments = _plotly_segments(trace, "y")
    np.testing.assert_allclose(
        segments, _matplotlib_segments(_matplotlib(yerr=rows), "y")
    )
    assert len(segments) == 4


@pytest.mark.parametrize("name", ["lolims", "uplims"])
def test_a_limit_at_a_point_without_a_bar_has_no_arrow(name):
    (trace,) = _plotly(errorevery=2, **{name: [False, True, False, True, False]}).data
    assert trace.line.color is None  # that of any other line


def test_a_point_without_a_bar_is_no_zero_in_the_file():
    # Plotly draws the caps of an error of 0, also for a null
    fig = _plotly(errorevery=2, capsize=3)
    array = json.loads(fig.to_json())["data"][0]["error_y"]["array"]
    values = np.frombuffer(base64.b64decode(array["bdata"]), array["dtype"])
    np.testing.assert_array_equal(values, [0.5, np.nan, 0.5, np.nan, 0.5])


def test_the_arrows_belong_to_the_line():
    line, *arrows = _plotly(
        lolims=True, xuplims=True, label="a", alpha=0.5, capsize=4
    ).data
    assert len(arrows) == 2
    assert line.legendgroup == "a"
    for arrow in arrows:
        assert (arrow.legendgroup, arrow.showlegend, arrow.opacity) == ("a", False, 0.5)
        assert arrow.marker.size == 8
        assert arrow.marker.color == line.error_y.color == line.line.color is not None
    *_, arrow = _plotly(lolims=True, color="red", ecolor="blue").data
    assert (arrow.marker.color, arrow.marker.size) == ("blue", 6)


def test_arrows_are_not_hidden_by_the_caps_of_plotly():
    assert _plotly().data[0].error_y.width is None
    assert _plotly(lolims=True).data[0].error_y.width == 0
    assert _plotly(lolims=True, capsize=4).data[0].error_y.width == 4


@pytest.mark.parametrize(
    ("errors", "symbol"),
    [({}, "line-ns-open"), ({"yerr": None}, "line-ew-open")],
)
def test_bars_alone_have_a_symbol_in_the_legend(errors, symbol):
    canvas, ax = Canvas.subplots()
    _errorbar(ax, fmt="none", label="a", ecolor="blue", **errors)
    ax.set_legend(True)
    bars, sample = canvas.get_plotly_fig().data
    assert (bars.showlegend, sample.showlegend) == (False, True)
    assert bars.legendgroup == sample.legendgroup == sample.name == "a"
    assert (sample.marker.symbol, sample.marker.color) == (symbol, "blue")
    ax.set_legend(False)
    (bars,) = canvas.get_plotly_fig().data
    assert not bars.showlegend


def test_two_error_bars_with_limits_have_two_colors():
    canvas, ax = Canvas.subplots()
    _errorbar(ax, uplims=True)
    _errorbar(ax, uplims=True)
    first, _, second, _ = canvas.get_plotly_fig().data
    assert first.line.color != second.line.color


def test_one_hover_text_per_point_also_for_the_arrows():
    texts = list("abcde")
    _, arrow = _plotly(uplims=SOME, xerr=None, hover=texts).data
    assert list(arrow.hovertext) == texts
    np.testing.assert_array_equal(np.isfinite(arrow.y), SOME)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_negative_scale_turns_the_limits(axis):
    lower, upper = {"x": ("xlolims", "xuplims"), "y": ("lolims", "uplims")}[axis]
    other = "xerr" if axis == "y" else "yerr"
    settings = {f"{axis}scale": -2.0}
    line, *arrows = _plotly(settings, **{lower: SOME, other: None}).data
    symbols = {arrow.marker.symbol for arrow in arrows}
    assert symbols == {"triangle-left" if axis == "x" else "triangle-down"}
    bars = line[f"error_{axis}"]
    size = 0.4 if axis == "x" else 1.0
    np.testing.assert_allclose(bars.arrayminus, size)
    np.testing.assert_allclose(bars.array, np.where(SOME, 0, size))

    canvas = Canvas()
    ax = canvas.add_subplot(**settings)
    _errorbar(ax, **{lower: SOME, other: None})
    _, axes = canvas.get_matplotlib_figaxs()
    (container,) = axes[0][0].containers
    _assert_same_arrows(arrows, container)


@pytest.mark.parametrize("by", ["invert_yaxis", "limits"])
def test_arrows_point_away_from_the_line_on_an_inverted_axis(by):
    canvas, ax = Canvas.subplots()
    _errorbar(ax, lolims=True, xerr=None)
    ax.invert_yaxis() if by == "invert_yaxis" else ax.set_ylim(7, 0)
    _, arrow = canvas.get_plotly_fig().data
    assert arrow.marker.symbol == "triangle-down"  # to larger values
    np.testing.assert_allclose(arrow.y, Y + 0.5)


def test_the_bars_have_their_length_on_a_symlog_axis():
    canvas, ax = Canvas.subplots()
    ax.errorbar([1, 2], [100.0, 1000.0], yerr=[[50, 500], [900, 9000]], uplims=[0, 1])
    ax.set_yscale("symlog")
    line, arrow = canvas.get_plotly_fig().data
    plain, points = Canvas.subplots()
    points.plot([1, 2], [50.0, 500.0])
    points.plot([1, 2], [1000.0, 1000.0])
    points.set_yscale("symlog")
    lower, upper = plain.get_plotly_fig().data
    np.testing.assert_allclose(line.y - line.error_y.arrayminus, lower.y)
    np.testing.assert_allclose(line.y + line.error_y.array, upper.y)
    np.testing.assert_allclose(arrow.y, [np.nan, lower.y[1]])


@pytest.mark.parametrize(
    "names",
    [
        ("elinewidth", "linewidth", "capthick"),
        ("linewidth", "capthick"),
        ("capthick",),
    ],
)
def test_the_width_of_the_bars(names):
    widths = {name: 3.0 + number for number, name in enumerate(names)}
    (trace,) = _plotly(**widths).data
    assert trace.error_y.thickness == 3
    if names != ("capthick",):  # Plotly has one width for bars and caps
        bars = _matplotlib(**widths).lines[2]
        assert all(isinstance(bar, LineCollection) for bar in bars)
        assert bars[0].get_linewidth() == [3]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(yerr=[0.1, 0.2]), "yerr must be one number"),
        (dict(xerr=[-1, 1, 1, 1, 1]), "xerr must not contain negative"),
        (dict(fmt="oo"), "two marker symbols"),
    ],
)
def test_wrong_values_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _plotly(**kwargs)
    with pytest.raises(ValueError):
        _matplotlib(**kwargs)


def test_errors_between_dates_are_refused_by_name():
    days = [datetime.datetime(2026, 1, day) for day in (1, 2)]
    canvas, ax = Canvas.subplots()
    ax.errorbar(days, [1, 2], xerr=datetime.timedelta(hours=2))
    ax.errorbar(days, [1, 2], yerr=0.5, uplims=True)  # these it can
    with pytest.raises(NotImplementedError, match="xerr between dates"):
        canvas.get_plotly_fig()
    line, arrow = canvas.plot_plotly(allow_unsupported=True).data
    assert list(arrow.x) == list(line.x) == days
    assert list(arrow.y) == [0.5, 1.5]


def test_errors_between_names_are_refused_by_name():
    canvas, ax = Canvas.subplots()
    ax.errorbar(["a", "b"], [1, 2], xerr=0.5)
    with pytest.raises(NotImplementedError, match="xerr between dates or names"):
        canvas.get_plotly_fig()


def test_every_backend_reads_the_format():
    canvas, ax = Canvas.subplots()
    _errorbar(ax, fmt="ro", errorevery=2, lolims=True)
    _, axes = canvas.get_matplotlib_figaxs()
    (container,) = axes[0][0].containers
    assert container.lines[0].get_marker() == "o"
    assert to_hex(container.lines[0].get_color()) == "#ff0000"
    assert "mark=*" in canvas.render(backend="tikzfigure").generate_tikz()
    assert ax._plotext_errors(ax.line_data[0], "y") == [0.5, 0, 0.5, 0, 0.5]
    canvas.render(backend="plotext").build()
