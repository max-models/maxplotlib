"""Stems, stairs and histograms stand or lie in Plotly where Matplotlib draws them."""

import datetime

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from maxplotlib import Canvas  # noqa: E402
from maxplotlib.subfigure.plotly_styles import plotly_color, plotly_dash  # noqa: E402

X = [1, 2, 4, 5]
Y = [2, 3, 1, 4]
ORIENTATIONS = ["vertical", "horizontal"]


def _plotly(draw, scale=None, limits=None):
    canvas, ax = Canvas.subplots()
    if scale is not None:
        ax.set_yscale(scale)
    if limits is not None:
        ax.set_ylim(*limits)
    draw(ax)
    ax.set_legend(True)
    return canvas.get_plotly_fig()


def _points(trace):
    return np.array([trace.x, trace.y], dtype=float).T


# --- stem -------------------------------------------------------------------------


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("bottom", [0, 1.5, -2])
def test_stems_heads_and_baseline_are_those_of_matplotlib(orientation, bottom):
    def draw(ax):
        return ax.stem(X, Y, orientation=orientation, bottom=bottom)

    stems, baseline, heads = _plotly(draw).data
    drawn = draw(Figure().subplots())

    segments = _points(stems).reshape(-1, 3, 2)
    assert np.isnan(segments[:, 2]).all()  # a gap after each stem
    np.testing.assert_allclose(segments[:, :2], drawn.stemlines.get_segments())
    np.testing.assert_allclose(_points(baseline), drawn.baseline.get_xydata())
    np.testing.assert_allclose(_points(heads), drawn.markerline.get_xydata())


@pytest.mark.parametrize(
    "formats",
    [
        {},
        {"linefmt": "r--"},
        {"linefmt": "C2:", "markerfmt": "gs", "basefmt": "k-."},
        {"markerfmt": "D", "basefmt": " "},
        {"markerfmt": "ro-"},
    ],
    ids=str,
)
def test_the_formats_of_stem(formats):
    def draw(ax):
        return ax.stem(X, Y, **formats)

    stems, baseline, heads = _plotly(draw).data
    drawn = draw(Figure().subplots())

    (color,) = drawn.stemlines.get_colors()
    assert stems.line.color == plotly_color(color)
    assert stems.line.width == drawn.stemlines.get_linewidth()[0]
    dash = plotly_dash(drawn.stemlines.get_linestyle()[0])
    assert stems.line.dash == dash
    assert heads.marker.color == plotly_color(drawn.markerline.get_color())
    symbols = {"o": "circle", "s": "square", "D": "diamond"}
    assert heads.marker.symbol == symbols[drawn.markerline.get_marker()]
    assert ("lines" in heads.mode) == (drawn.markerline.get_linestyle() != "None")
    if drawn.baseline.get_linestyle() == "None":
        assert baseline.mode == "none"
    else:
        assert baseline.mode == "lines"
        assert baseline.line.color == plotly_color(drawn.baseline.get_color())
        assert baseline.line.dash == plotly_dash(drawn.baseline.get_linestyle())


def test_stem_refuses_a_color_as_matplotlib_does():
    with pytest.raises(TypeError, match="color"):
        _plotly(lambda ax: ax.stem(X, Y, color="red"))


@pytest.mark.parametrize("markerfmt", ["o", " "])
def test_stem_has_one_legend_entry_for_all_parts(markerfmt):
    traces = _plotly(lambda ax: ax.stem(X, Y, label="s", markerfmt=markerfmt)).data
    (shown,) = [trace for trace in traces if trace.showlegend]
    assert (shown.name, shown.mode) == ("s", "markers" if markerfmt == "o" else "lines")
    assert {trace.legendgroup for trace in traces} == {"s"}
    unnamed = _plotly(lambda ax: ax.stem(X, Y)).data
    assert not any(trace.showlegend for trace in unnamed)


def test_stems_at_dates_and_categories():
    days = [datetime.date(2026, 1, day) for day in (3, 1, 2)]
    stems, baseline, _ = _plotly(lambda ax: ax.stem(days, [1, 2, 3])).data
    assert list(stems.x[:3]) == [days[0], days[0], None]
    assert list(baseline.x) == [days[1], days[0]]
    _, baseline, heads = _plotly(lambda ax: ax.stem(["b", "a"], [1, 2])).data
    assert list(baseline.x) == list(heads.x) == ["b", "a"]


def test_stem_without_data_is_empty():
    assert not _plotly(lambda ax: ax.stem([], [])).data


def test_stems_on_a_symlog_axis():
    stems, baseline, heads = _plotly(
        lambda ax: ax.stem(X, [9, 99, 0, -9], bottom=9), "symlog"
    ).data
    np.testing.assert_allclose(heads.y, [1, 2, 0, -1])
    assert list(baseline.y) == [1, 1]
    np.testing.assert_allclose(_points(stems)[0::3, 1], 1)
    np.testing.assert_allclose(_points(stems)[1::3, 1], heads.y)


@pytest.mark.parametrize(
    ("limits", "base"), [(None, 0.5), ((0.01, None), 0.001), ((20, None), 0.5)]
)
def test_stems_and_stairs_reach_below_a_log_axis(limits, base):
    def draw(ax):
        ax.stem(X, [10, 100, 1000, 5])
        ax.stairs([10, 5], [1, 2, 3])

    stems, baseline, _, stairs = _plotly(draw, "log", limits).data
    np.testing.assert_allclose(_points(stems)[0::3, 1], base)
    np.testing.assert_allclose(baseline.y, base)
    np.testing.assert_allclose(stairs.y[[0, -1]], base)


def test_a_positive_bottom_stays_on_a_log_axis():
    _, baseline, _ = _plotly(lambda ax: ax.stem(X, Y, bottom=0.5), "log").data
    assert list(baseline.y) == [0.5, 0.5]


# --- stairs -----------------------------------------------------------------------


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("edges", [None, [1, 2, 4, 5]])
@pytest.mark.parametrize("baseline", [0, 1.5, [1, 0, 2], None])
@pytest.mark.parametrize("values", [[2, 5, 3], [2, np.nan, 3]])
def test_stairs_have_the_corners_of_matplotlib(values, baseline, edges, orientation):
    def draw(ax):
        return ax.stairs(values, edges, baseline=baseline, orientation=orientation)

    (trace,) = _plotly(draw).data
    path = draw(Figure().subplots()).get_path()
    points = _points(trace)
    gaps = np.isnan(points).any(axis=1)
    np.testing.assert_allclose(points[~gaps], path.vertices)
    assert gaps.sum() == (path.codes == path.MOVETO).sum() - 1


def test_stairs_between_dates():
    days = [datetime.date(2026, 1, day) for day in (1, 2, 3)]
    (trace,) = _plotly(lambda ax: ax.stairs([1, 2], days)).data
    assert list(trace.x) == [days[index] for index in (0, 0, 1, 1, 2, 2)]
    assert list(trace.y) == [0, 1, 1, 2, 2, 0]


@pytest.mark.parametrize(
    ("style", "face", "edge"),
    [
        ({"color": "red"}, "red", None),
        ({"color": "red", "facecolor": "blue"}, "blue", None),
        ({"color": "red", "edgecolor": "lime"}, "red", None),
        ({"color": "red", "edgecolor": "lime", "linewidth": 2}, "red", ("lime", 2)),
        ({"facecolor": "blue", "linewidth": 2}, "blue", None),
    ],
    ids=str,
)
def test_filled_stairs(style, face, edge):
    def draw(ax):
        return ax.stairs([1, 2], fill=True, **style)

    (trace,) = _plotly(draw).data
    patch = draw(Figure().subplots())
    assert (trace.fill, trace.fillcolor) == ("toself", face)
    assert to_hex(face) == to_hex(patch.get_facecolor())
    if edge is None:
        assert trace.line.width == 0
        assert patch.get_linewidth() == 0 or patch.get_edgecolor()[3] == 0
    else:
        assert (trace.line.color, trace.line.width) == edge
        assert to_hex(edge[0]) == to_hex(patch.get_edgecolor())


def test_the_line_of_stairs_takes_the_edge_color():
    (trace,) = _plotly(lambda ax: ax.stairs([1, 2], color="red", edgecolor="blue")).data
    assert (trace.fill, trace.line.color) == (None, "blue")
    (trace,) = _plotly(lambda ax: ax.stairs([1, 2], color="red", alpha=0.5)).data
    assert (trace.line.color, trace.opacity) == ("red", 0.5)


# --- hist -------------------------------------------------------------------------


@pytest.mark.parametrize("options", [{}, {"density": True}, {"cumulative": True}])
def test_a_histogram_along_x(options):
    def draw(ax, **kwargs):
        ax.hist([1, 2, 2, 3], bins=[0, 1, 2, 3, 4], **options, **kwargs)

    (upright,) = _plotly(draw).data
    (lying,) = _plotly(lambda ax: draw(ax, orientation="horizontal")).data

    assert (upright.orientation, lying.orientation) == ("v", "h")
    assert list(lying.y) == list(upright.x) == [1, 2, 2, 3]
    assert lying.x is upright.y is None
    assert lying.ybins.to_plotly_json() == upright.xbins.to_plotly_json()
    assert lying.histnorm == upright.histnorm
    assert lying.cumulative.to_plotly_json() == upright.cumulative.to_plotly_json()


def test_the_number_of_bins_along_x():
    (trace,) = _plotly(
        lambda ax: ax.hist([1, 2], bins=7, orientation="horizontal")
    ).data
    assert (trace.nbinsy, trace.nbinsx) == (7, None)
