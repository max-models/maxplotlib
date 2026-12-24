"""The limits of the Matplotlib backend are those of Matplotlib's own axes."""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

DATA = {
    "line": lambda ax: ax.plot([1, 100], [1, 100]),
    "negative values too": lambda ax: ax.plot([-50, 100], [1, 100]),
    "image": lambda ax: ax.imshow([[1, 2], [3, 4]], extent=(1, 3, 1, 2)),
    "image to the left": lambda ax: ax.imshow([[1, 2], [3, 4]], extent=(2, 1, 1, 2)),
}
LIMITS = {
    "none": lambda ax: None,
    "both": lambda ax: ax.set_xlim(1, 50),
    "both at an end of the image": lambda ax: ax.set_xlim(2, 3),
    "left": lambda ax: ax.set_xlim(left=2),
    "right": lambda ax: ax.set_xlim(right=50),
    "wrong way round": lambda ax: ax.set_xlim(50, 2),
    "axis list": lambda ax: ax.axis([2, 50, 3, 40]),
    "axis keyword": lambda ax: ax.axis(xmin=2),
    "axis list and set_xlim": lambda ax: (ax.axis([2, 50, 3, 40]), ax.set_xlim(5)),
}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _assert_same_limits(draw):
    canvas, ax = Canvas.subplots()
    draw(ax)
    _, reference = plt.subplots()
    draw(reference)
    _, axes = canvas.render(backend="matplotlib")
    drawn = axes[0][0]
    assert drawn.get_xlim() == pytest.approx(reference.get_xlim())
    assert drawn.get_ylim() == pytest.approx(reference.get_ylim())


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("scale", ["linear", "log", "symlog"])
@pytest.mark.parametrize("limits", LIMITS)
@pytest.mark.parametrize("data", DATA)
def test_limits_are_those_of_matplotlib(data, limits, scale, invert):
    def draw(ax):
        DATA[data](ax)
        ax.set_xscale(scale)
        LIMITS[limits](ax)
        if invert:
            ax.invert_xaxis()

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # two equal limits on the way
        _assert_same_limits(draw)


@pytest.mark.parametrize("scale", ["linear", "log", "symlog"])
@pytest.mark.parametrize("limits", [(1, 50), (2, None), (None, 50), (50, 2)])
def test_y_limits_are_those_of_matplotlib(limits, scale):
    def draw(ax):
        ax.plot([1, 100], [1, 100])
        ax.set_yscale(scale)
        ax.set_ylim(*limits)

    _assert_same_limits(draw)


def test_a_limit_of_zero_is_left_out_on_a_log_axis():
    def draw(ax):
        ax.plot([1, 100], [1, 100])
        ax.set_xscale("log")
        ax.set_xlim(0, 50)

    with pytest.warns(UserWarning, match="non-positive"):
        _assert_same_limits(draw)


def test_a_twin_sets_one_end_of_the_shared_x_axis():
    canvas, ax = Canvas.subplots()
    _, reference = plt.subplots()
    for axes, twin in ((ax, canvas.twinx()), (reference, reference.twinx())):
        axes.plot([1, 100], [1, 100])
        axes.set_xscale("log")
        twin.plot([1, 100], [5, 6])
        twin.set_xlim(right=50)

    _, axes = canvas.render(backend="matplotlib")
    assert axes[0][0].get_xlim() == pytest.approx(reference.get_xlim())


def test_an_imported_figure_keeps_its_limits_with_a_new_scale():
    fig, ax = plt.subplots()
    ax.plot([1, 100], [1, 100])
    ax.set_xlim(2, 50)
    canvas = Canvas.from_matplotlib(fig)
    canvas.subplot(0, 0).set_xscale("log")

    _, axes = canvas.render(backend="matplotlib")
    assert (axes[0][0].get_xscale(), axes[0][0].get_xlim()) == ("log", (2, 50))
