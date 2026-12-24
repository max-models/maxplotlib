"""Every marker of Matplotlib is one of its own in Plotly, or refused by name."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

NOTHING = ["None", "none", " ", ""]
NAMES = [m for m in MarkerStyle.markers if isinstance(m, str) and m not in NOTHING]
WITHOUT_INSIDE = [name for name in NAMES if not MarkerStyle(name).is_filled()]
NOT_IN_PLOTLY = [
    *(m for m in MarkerStyle.markers if not isinstance(m, str)),
    "$f$",
    (5, 1),
    (5, 1, 30),
    [(0, 0), (1, 1), (1, 0)],
    Path([(0, 0), (1, 1), (1, 0)]),
    MarkerStyle("o", fillstyle="left"),
    MarkerStyle("s", transform=Affine2D().rotate_deg(20)),
    MarkerStyle(7),  # named by its number
]
METHODS = ["plot", "scatter", "step", "errorbar"]


def _canvas(method, **kwargs):
    canvas, ax = Canvas.subplots()
    getattr(ax, method)([1, 2], [1, 2], **kwargs)
    return canvas


def _trace(method, **kwargs):
    (trace,) = _canvas(method, **kwargs).get_plotly_fig().data
    return trace


@pytest.mark.parametrize("method", METHODS)
def test_each_marker_has_a_symbol_of_its_own(method):
    looks = {}
    for name in NAMES:
        marker = _trace(method, marker=name).marker
        looks[name] = (marker.symbol, marker.size)
    if method == "scatter":  # both are squares in Matplotlib too
        assert looks.pop(",") == looks["s"]
    assert len(set(looks.values())) == len(looks) >= 24
    circles = [name for name, look in looks.items() if look[0] == "circle"]
    assert circles == [".", "o"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("marker", NOT_IN_PLOTLY, ids=str)
def test_other_markers_are_refused(method, marker):
    canvas = _canvas(method, marker=marker)
    canvas.subplot(0, 0).plot([1, 2], [2, 1])
    with pytest.raises(NotImplementedError, match="Plotly has no marker") as error:
        canvas.get_plotly_fig()
    name = 7 if marker is NOT_IN_PLOTLY[-1] else marker
    assert repr(name) in str(error.value)
    (line,) = canvas.plot_plotly(allow_unsupported=True).data
    assert list(line.y) == [2, 1]


@pytest.mark.parametrize("method", METHODS)
def test_other_ways_to_name_a_marker(method):
    assert _trace(method, marker=MarkerStyle("p")).marker.symbol == "pentagon"
    assert _trace(method, marker="star-diamond").marker.symbol == "star-diamond"
    assert _trace(method, marker="square-open").marker.symbol == "square-open"


@pytest.mark.parametrize("name", WITHOUT_INSIDE)
def test_markers_without_an_inside_have_lines(name):
    line = _trace("plot", marker=name, color="red", markerfacecolor="blue").marker
    assert (line.color, line.line.width) == ("red", 1)
    points = _trace("scatter", marker=name, color="red").marker
    assert (points.color, points.line.width) == ("red", 1.5)  # as in Matplotlib
    points = _trace("scatter", marker=name, c=[1.0, 2.0], linewidth=3).marker
    assert (list(points.color), points.line.width) == ([1, 2], 3)
    assert points.symbol.endswith("-open")  # else its lines would not have the color


@pytest.mark.parametrize("name", ["p", "d", "X"])
def test_a_marker_without_a_face_is_open(name):
    symbol = _trace("plot", marker=name).marker.symbol
    line = _trace("plot", marker=name, markerfacecolor="none").marker
    points = _trace("scatter", marker=name, facecolor="none", edgecolor="red").marker
    assert line.symbol == points.symbol == f"{symbol}-open"


def test_the_small_markers():
    sizes = {name: _trace("plot", marker=name).marker.size for name in ".,o"}
    assert sizes == {".": 3, ",": 1, "o": None}  # 6 is Plotly's
    assert _trace("plot", marker=".", markersize=9).marker.size == 4.5
    circle, point = (_trace("scatter", marker=m, s=[9, 36]).marker.size for m in "o.")
    np.testing.assert_allclose(point, np.array(circle) / 2)
    assert _trace("scatter", marker=",", s=9).marker.size == 4


@pytest.mark.parametrize("name", NOTHING)
def test_no_marker(name):
    assert _trace("scatter", marker=name).mode == "none"
    assert _trace("plot", marker=name).mode == "lines"
