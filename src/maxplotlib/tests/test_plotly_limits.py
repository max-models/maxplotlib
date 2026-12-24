"""Limits, scales and directions of the axes in the Plotly backend are Matplotlib's."""

import json
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

Z = [[1, 2, 3], [4, 5, 6]]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _ends(axis):
    """The values at both ends of a Plotly axis, ``None`` where the data set it."""
    if axis.range is not None:
        ends = list(axis.range)
        assert None not in ends  # plotly.js drops such a range when it draws again
    else:
        options = axis.autorangeoptions
        ends = [options.minallowed, options.maxallowed]
        if axis.autorange == "reversed":
            ends.reverse()
    if axis.type == "log":
        ends = [None if end is None else 10**end for end in ends]
    return ends


def _direction(axis):
    """-1 when a Plotly axis runs from its largest to its smallest value."""
    if axis.range is not None:
        return np.sign(axis.range[1] - axis.range[0])
    return -1 if axis.autorange == "reversed" else 1


def _assert_as_matplotlib(axis, limits):
    """Compare the ends that are set and the direction with Matplotlib's limits."""
    ends = _ends(axis)
    for end, limit in zip(ends, limits, strict=True):
        if end is not None:
            assert end == pytest.approx(limit)
    assert _direction(axis) == np.sign(limits[1] - limits[0])
    return [end is not None for end in ends]


def _axes(draw):
    """The Plotly layout of one subplot, and Matplotlib's own axes after the same calls."""
    canvas, ax = Canvas.subplots()
    draw(ax)
    _, reference = plt.subplots()
    draw(reference)
    return canvas.get_plotly_fig().layout, reference


SET = {
    "none": (lambda ax: None, [False, False]),
    "both": (lambda ax: ax.set_xlim(2, 50), [True, True]),
    "left": (lambda ax: ax.set_xlim(left=2), [True, False]),
    "right": (lambda ax: ax.set_xlim(right=50), [False, True]),
    "wrong way round": (lambda ax: ax.set_xlim(50, 2), [True, True]),
    "axis list": (lambda ax: ax.axis([2, 50, 3, 40]), [True, True]),
    "axis keyword": (lambda ax: ax.axis(xmin=2), [True, False]),
    "axis equal and limits": (
        lambda ax: (ax.axis("equal"), ax.set_xlim(2, 50)),
        [True, True],
    ),
    "axis list and set_xlim": (
        lambda ax: (ax.axis([2, 50, 3, 40]), ax.set_xlim(left=5)),
        [True, True],
    ),
}


@pytest.mark.parametrize("inversions", [0, 1, 2])
@pytest.mark.parametrize("scale", ["linear", "log"])
@pytest.mark.parametrize("name", SET)
def test_limits_are_those_of_matplotlib(name, scale, inversions):
    set_limits, ends = SET[name]

    def draw(ax):
        ax.plot([1, 100], [1, 100])
        ax.set_xscale(scale)
        set_limits(ax)
        for _ in range(inversions):
            ax.invert_xaxis()

    layout, reference = _axes(draw)
    axis = layout.xaxis
    assert (axis.type == "log") == (scale == "log")
    assert _assert_as_matplotlib(axis, reference.get_xlim()) == (
        ends[::-1] if inversions % 2 else ends
    )


@pytest.mark.parametrize("limits", [(1, 5), (5, 1), (None, 5)])
def test_y_limits_and_inversion(limits):
    def draw(ax):
        ax.plot([0, 1], [0, 10])
        ax.set_ylim(*limits)
        ax.invert_yaxis()

    layout, ax = _axes(draw)
    _assert_as_matplotlib(layout.yaxis, ax.get_ylim())
    assert layout.xaxis.range is None


@pytest.mark.parametrize("limits", [(1, 50), (1, None), None])
def test_symlog_limits_are_on_the_drawn_scale(limits):
    canvas, ax = Canvas.subplots()
    ax.plot([-100, 100], [0, 1])
    ax.set_xscale("symlog")
    if limits is None:
        ax.axis([1, 50, 0, 1])
        limits = 1, 50
    else:
        ax.set_xlim(*limits)

    assert _ends(canvas.get_plotly_fig().layout.xaxis) == [
        None if limit is None else pytest.approx(np.log10(1 + limit))
        for limit in limits
    ]


@pytest.mark.parametrize(
    ("limits", "expected", "direction"),
    [
        ((0, 10), [None, 10], 1),
        ((-1, None), [None, None], 1),
        ((10, 0), [10, None], -1),
        ((0, -1), [None, None], -1),
    ],
)
def test_a_limit_that_is_not_on_a_log_axis_is_left_out(limits, expected, direction):
    canvas, ax = Canvas.subplots()
    ax.plot([1, 100], [1, 100])
    ax.set_xscale("log")
    ax.set_xlim(*limits)

    with pytest.warns(UserWarning, match="not on a log axis"):
        axis = canvas.get_plotly_fig().layout.xaxis
    assert _ends(axis) == expected
    assert _direction(axis) == direction


# --- places on log axes -------------------------------------------------------------


def _bars(ax):
    ax.bar([10, 100], [20, 200])
    ax.bar_label()


PLACED = {
    "text": (lambda ax: ax.text(100, 20, "t"), [(100, 20)], None),
    "annotate": (lambda ax: ax.annotate("t", (100, 20)), [(100, 20)], None),
    "annotate from": (
        lambda ax: ax.annotate("t", (100, 20), xytext=(10, 2), arrowprops={}),
        [(100, 20)],
        (1, np.log10(2)),
    ),
    "arrow": (lambda ax: ax.arrow(10, 2, 90, 18), [(100, 20)], (1, np.log10(2))),
    "quiver": (
        lambda ax: ax.quiver([10], [2], [90], [18]),
        [(100, 20)],
        (1, np.log10(2)),
    ),
    "bar_label": (_bars, [(10, 20), (100, 200)], None),
}


@pytest.mark.parametrize("name", PLACED)
def test_annotations_on_log_axes_are_placed_by_the_logarithm(name):
    draw, places, tail = PLACED[name]
    canvas, ax = Canvas.subplots()
    ax.set_xscale("log")
    ax.set_yscale("log")
    draw(ax)

    notes = canvas.get_plotly_fig().layout.annotations
    np.testing.assert_allclose([(n.x, n.y) for n in notes], np.log10(places))
    if tail is not None:
        np.testing.assert_allclose((notes[0].ax, notes[0].ay), tail)


def test_only_the_log_axis_takes_the_logarithm():
    canvas, ax = Canvas.subplots()
    ax.set_xscale("log")
    ax.text(100, 20, "data")
    ax.text(0.5, 0.25, "axes", transform="axes")
    ax.text(0.5, 0.25, "figure", transform="figure")
    ax.axvline(100)
    ax.hlines(3, 10, 100)
    ax.set_xticks([10, 100])

    layout = canvas.get_plotly_fig().layout
    assert [(n.x, n.y) for n in layout.annotations] == [(2, 20), *[(0.5, 0.25)] * 2]
    assert [(s.x0, s.x1) for s in layout.shapes] == [(100, 100), (10, 100)]
    assert list(layout.xaxis.tickvals) == [10, 100]


@pytest.mark.parametrize(
    "draw",
    [
        lambda ax: ax.text(0, 1, "t"),
        lambda ax: ax.annotate("t", (1, -1)),
        lambda ax: ax.arrow(0, 1, 5, 5),
    ],
)
def test_an_annotation_that_is_not_on_a_log_axis_is_left_out(draw):
    canvas, ax = Canvas.subplots()
    ax.set_xscale("log")
    ax.set_yscale("log")
    draw(ax)
    ax.text(10, 10, "kept")

    with pytest.warns(UserWarning, match="not on a log axis"):
        notes = canvas.get_plotly_fig().layout.annotations
    assert [n.text for n in notes] == ["kept"]


# --- images -------------------------------------------------------------------------

RGB = np.full((2, 3, 3), 0.5)
IMAGES = {
    "matshow": lambda ax: ax.matshow(Z),
    "matshow lower": lambda ax: ax.matshow(Z, origin="lower"),
    "spy": lambda ax: ax.spy(Z),
    "spy lower": lambda ax: ax.spy(Z, origin="lower"),
    "spy markers": lambda ax: ax.spy(Z, markersize=2),
    "imshow": lambda ax: ax.imshow(Z),
    "imshow lower": lambda ax: ax.imshow(Z, origin="lower"),
    "RGB": lambda ax: ax.imshow(RGB),
    "RGB lower": lambda ax: ax.imshow(RGB, origin="lower"),
    "extent": lambda ax: ax.imshow(Z, extent=(0, 3, 0, 2)),
    "extent downwards": lambda ax: ax.imshow(Z, extent=(0, 3, 2, 0)),
    "extent to the left": lambda ax: ax.imshow(Z, extent=(3, 0, 0, 2), origin="lower"),
    "two images": lambda ax: (ax.imshow(Z), ax.imshow(Z, origin="lower")),
    "image and line": lambda ax: (ax.imshow(Z), ax.plot([0, 1], [0, 1])),
}
CHANGES = {
    "alone": lambda ax: None,
    "inverted": lambda ax: ax.invert_yaxis(),
    "limits": lambda ax: ax.set_ylim(0, 1),
    "top": lambda ax: ax.set_ylim(top=0.9),
    "bottom": lambda ax: ax.set_ylim(bottom=0.8),
}


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("name", IMAGES)
def test_images_run_in_the_direction_of_matplotlib(name, change):
    def draw(ax):
        IMAGES[name](ax)
        CHANGES[change](ax)

    layout, ax = _axes(draw)
    _assert_as_matplotlib(layout.yaxis, ax.get_ylim())
    _assert_as_matplotlib(layout.xaxis, ax.get_xlim())


def test_an_upright_image_says_so():
    """Plotly turns the y axis of an RGB image around when nothing is set."""
    layout, _ = _axes(IMAGES["RGB lower"])
    assert layout.yaxis.autorange is True


def test_an_image_of_a_layer_that_is_not_drawn_does_not_turn_the_axis():
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [0, 1], layer=0)
    ax.matshow(Z, layer=1)

    assert canvas.get_plotly_fig(layers=[0]).layout.yaxis.autorange is None
    assert canvas.get_plotly_fig().layout.yaxis.autorange == "reversed"


# --- hidden axes, modes, labels -----------------------------------------------------


@pytest.mark.parametrize(
    "hide", [lambda ax: ax.set_axis_off(), lambda ax: ax.axis("off")]
)
@pytest.mark.parametrize("change", ["alone", "limits", "inverted"])
def test_hidden_axes(hide, change):
    def draw(ax):
        ax.plot([0, 1], [0, 1])
        hide(ax)
        CHANGES[change](ax)

    layout, ax = _axes(draw)
    assert not ax.axison
    assert (layout.xaxis.visible, layout.yaxis.visible) == (False, False)
    _assert_as_matplotlib(layout.yaxis, ax.get_ylim())


def test_hidden_axes_keep_their_equal_scales():
    layout, _ = _axes(
        lambda ax: (ax.plot([0, 1], [0, 1]), ax.axis("equal"), ax.set_axis_off())
    )
    assert (layout.yaxis.visible, layout.yaxis.scaleanchor) == (False, "x")


@pytest.mark.parametrize("mode", ["auto", "tight", "on", True])
def test_a_mode_of_axis_is_not_taken_for_limits(mode):
    layout, _ = _axes(lambda ax: (ax.plot([0, 1], [0, 1]), ax.axis(mode)))
    assert layout.xaxis.range is None
    assert layout.xaxis.visible is None


@pytest.mark.parametrize("method", ["bar", "barh"])
@pytest.mark.parametrize("names", [[1, 2], ["a", "b"]], ids=str)
@pytest.mark.parametrize("values", [[3, 4], [3.0, 4.5]], ids=str)
def test_bar_label_without_arguments(method, names, values):
    canvas, ax = Canvas.subplots()
    getattr(ax, method)(names, values)
    ax.bar_label()

    notes = canvas.get_plotly_fig().layout.annotations
    _, axes = canvas.render(backend="matplotlib")
    assert [n.text for n in notes] == [text.get_text() for text in axes[0][0].texts]
    places = [(n.x, n.y) if method == "bar" else (n.y, n.x) for n in notes]
    assert places == list(zip(names, values, strict=True))


@pytest.mark.parametrize("direction", ["upright", "inverted", "limits"])
@pytest.mark.parametrize("method", ["bar", "barh"])
def test_bar_labels_are_beyond_the_end_of_their_bar(method, direction):
    axis, anchor, shift, align = (
        ("y", "yanchor", "yshift", "get_va")
        if method == "bar"
        else ("x", "xanchor", "xshift", "get_ha")
    )

    def draw(ax):
        bars = getattr(ax, method)([1, 2], [3, -4])
        if direction == "inverted":
            getattr(ax, f"invert_{axis}axis")()
        elif direction == "limits":
            getattr(ax, f"set_{axis}lim")(5, -5)
        ax.bar_label(*([] if bars is None else [bars]), padding=5)

    layout, reference = _axes(draw)
    drawn = [(note[anchor], note[shift]) for note in layout.annotations]
    index = 1 if axis == "y" else 0
    assert drawn == [
        (getattr(text, align)(), text.xyann[index]) for text in reference.texts
    ]


def test_clabel_without_arguments_labels_the_lines():
    canvas, ax = Canvas.subplots()
    ax.contour([0, 1, 2], [0, 1], Z)
    ax.clabel()

    (contour,) = canvas.get_plotly_fig().data
    assert contour.contours.showlabels is True
    _, axes = canvas.render(backend="matplotlib")
    assert axes[0][0].texts


# --- twins and shared axes ----------------------------------------------------------


def _with_twin(draw, draw_twin):
    """The three Plotly axes and the two Matplotlib axes of a subplot with a twin."""
    canvas, ax = Canvas.subplots()
    twin = canvas.twinx(0, 0)
    ax.plot([1, 10], [1, 10])
    twin.plot([1, 10], [100, 200])
    draw(ax)
    draw_twin(twin)
    layout = canvas.get_plotly_fig().layout
    _, axes = canvas.render(backend="matplotlib")
    return layout, axes[0][0], canvas._matplotlib_twin_axes[0, 0]


def _settings(limits, ticks, scale, color):
    def draw(ax):
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.set_yscale(scale)
        ax.set_ylabel(color)
        ax.tick_params(axis="y", labelcolor=color)

    return draw


def test_each_y_axis_of_a_twin_has_its_own_settings():
    layout, ax, twin = _with_twin(
        _settings((0, 5), [0, 5], "linear", "red"),
        _settings((300, 1), [1, 100], "log", "blue"),
    )
    _assert_as_matplotlib(layout.yaxis, ax.get_ylim())
    _assert_as_matplotlib(layout.yaxis2, twin.get_ylim())
    axes = layout.yaxis, layout.yaxis2
    assert [axis.type for axis in axes] == [None, "log"]
    assert [list(axis.tickvals) for axis in axes] == [[0, 5], [1, 100]]
    assert [axis.title.text for axis in axes] == ["red", "blue"]
    assert [axis.tickfont.color for axis in axes] == ["red", "blue"]


@pytest.mark.parametrize("which", [0, 1])
def test_settings_of_one_y_axis_leave_the_other_alone(which):
    draws = [lambda ax: None, lambda ax: None]
    draws[which] = lambda ax: (ax.set_ylim(0, 5), ax.set_axis_off())
    layout, _, _ = _with_twin(*draws)
    axes = [layout.yaxis, layout.yaxis2]
    assert (axes[which].range, axes[which].visible) == ((0, 5), False)
    other = axes[1 - which]
    assert (other.range, other.autorange, other.visible) == (None, None, None)
    assert layout.xaxis.visible is (False if which == 0 else None)
    assert layout.yaxis2.tickmode == "auto"  # not at the ticks of the first axis


NOTHING = (None, None)
SHARED = {
    "first": ((2, 8), 0, NOTHING, 0),
    "twin": (NOTHING, 0, (2, 8), 0),
    "one end each": ((2, None), 0, (None, 8), 0),
    "the twin's win": ((2, 8), 0, (3, 9), 0),
    "first inverted": ((2, 8), 1, NOTHING, 0),
    "twin inverted": ((2, 8), 0, NOTHING, 1),
    "both inverted": ((2, 8), 1, NOTHING, 1),
    "without limits": (NOTHING, 0, NOTHING, 1),
    "limits after an inversion": (NOTHING, 1, (2, 8), 0),
}


@pytest.mark.parametrize("name", SHARED)
def test_both_subplots_of_a_twin_set_the_shared_axis(name):
    limits, inversions, twin_limits, twin_inversions = SHARED[name]

    def settings(limits, inversions):
        def draw(ax):
            ax.set_xlim(*limits)
            for _ in range(inversions):
                ax.invert_xaxis()

        return draw

    layout, ax, _ = _with_twin(
        settings(limits, inversions), settings(twin_limits, twin_inversions)
    )
    _assert_as_matplotlib(layout.xaxis, ax.get_xlim())
    given = limits != NOTHING or twin_limits != NOTHING
    assert (_ends(layout.xaxis) != [None, None]) == given


@pytest.mark.parametrize("which", [0, 1])
def test_texts_of_a_twin_follow_the_scale_of_the_shared_axis(which):
    canvas, ax = Canvas.subplots()
    twin = canvas.twinx(0, 0)
    (ax, twin)[which].set_xscale("log")
    ax.text(100, 1, "first")
    twin.text(100, 1, "twin")

    layout = canvas.get_plotly_fig().layout
    assert layout.xaxis.type == "log"
    assert {n.text: (n.x, n.y) for n in layout.annotations} == {
        "first": (2, 1),
        "twin": (2, 1),
    }


def test_data_of_a_twin_follow_a_symlog_axis():
    canvas, ax = Canvas.subplots()
    ax.set_xscale("symlog")
    canvas.twinx(0, 0).plot([0, 99], [0, 1])

    (trace,) = canvas.get_plotly_fig().data
    np.testing.assert_allclose(trace.x, [0, 2])


def test_an_image_in_a_twin_sets_the_direction_of_the_shared_axis():
    layout, ax, twin = _with_twin(
        lambda ax: None, lambda ax: ax.imshow(Z, extent=(3, 0, 2, 0))
    )
    _assert_as_matplotlib(layout.xaxis, ax.get_xlim())
    _assert_as_matplotlib(layout.yaxis2, twin.get_ylim())
    assert layout.yaxis.autorange is None


@pytest.mark.parametrize("inverted", [False, True])
def test_the_hover_area_of_a_span_uses_the_ends_that_are_drawn(inverted):
    canvas, ax = Canvas.subplots()
    twin = canvas.twinx(0, 0)
    ax.set_xlim(0, 100)
    if inverted:
        ax.invert_xaxis()
    twin.axhspan(1, 2, xmin=0.1, xmax=0.3, hover="region")

    (area,) = canvas.get_plotly_fig().data
    expected = [70, 90] if inverted else [10, 30]
    np.testing.assert_allclose([min(area.x), max(area.x)], expected)


def test_a_stacked_bar_beside_a_twin_keeps_its_place():
    canvas, ax = Canvas.subplots()
    canvas.twinx(0, 0).plot([0, 1], [0, 1])
    ax.bar([0, 1], [1, 2], bottom=[1, 1])
    assert canvas.get_plotly_fig().layout.barmode == "overlay"


@pytest.mark.parametrize("cell", [0, 1])
@pytest.mark.parametrize("change", ["limits", "bottom", "inverted"])
def test_shared_axes_have_the_range_set_in_any_cell(change, cell):
    canvas, rows = Canvas.subplots(ncols=2, sharey=True)
    for ax in rows:
        ax.plot([0, 1], [0, 1])
    CHANGES[change](rows[cell])

    layout = canvas.get_plotly_fig().layout
    _, axes = canvas.render(backend="matplotlib")
    for axis, ax in zip((layout.yaxis, layout.yaxis2), axes[0], strict=True):
        _assert_as_matplotlib(axis, ax.get_ylim())
    assert _ends(layout.yaxis) == _ends(layout.yaxis2)


def _image(ax, **kwargs):
    ax.imshow(Z, aspect="auto", **kwargs)


SHARED_CELLS = {
    "limits, then an image": (
        lambda ax: (_image(ax), ax.set_ylim(0, 1)),
        _image,
        [True, True],
    ),
    "one limit, then an image": (
        lambda ax: ax.set_ylim(bottom=-3),
        _image,
        [True, False],
    ),
    "one end in each cell": (
        lambda ax: ax.set_ylim(bottom=-3),
        lambda ax: ax.set_ylim(top=5),
        [True, True],
    ),
    "the later limit": (
        lambda ax: ax.set_ylim(0, 5),
        lambda ax: ax.set_ylim(0, 7),
        [True, True],
    ),
    "the last image": (
        _image,
        lambda ax: _image(ax, origin="lower"),
        [False, False],
    ),
    "an inversion, then an image": (
        lambda ax: ax.invert_yaxis(),
        _image,
        [False, False],
    ),
    "an image, then an inversion": (
        _image,
        lambda ax: ax.invert_yaxis(),
        [False, False],
    ),
    "two inversions": (
        lambda ax: ax.invert_yaxis(),
        lambda ax: ax.invert_yaxis(),
        [False, False],
    ),
}


@pytest.mark.parametrize("name", SHARED_CELLS)
def test_cells_with_shared_axes_agree_as_in_matplotlib(name):
    first, second, ends = SHARED_CELLS[name]
    canvas, cells = Canvas.subplots(ncols=2, sharey=True)
    _, references = plt.subplots(ncols=2, sharey=True)
    for draw, cell, reference in zip((first, second), cells, references, strict=True):
        for ax in (cell, reference):
            ax.plot([0, 1], [0, 1])
            draw(ax)

    layout = canvas.get_plotly_fig().layout
    for axis in (layout.yaxis, layout.yaxis2):
        assert _assert_as_matplotlib(axis, references[0].get_ylim()) == ends


# --- shared scales ------------------------------------------------------------------


def _grid(sharex, sharey):
    canvas, cells = Canvas.subplots(nrows=2, ncols=2, sharex=sharex, sharey=sharey)
    cells = [ax for row in cells for ax in row]
    for ax in cells:
        ax.plot([1, 10], [1, 100])
    return canvas, cells


def _plotly_and_matplotlib(canvas):
    """The Plotly and the Matplotlib axes of every cell of a 2 x 2 canvas."""
    fig = canvas.get_plotly_fig()
    _, axes = canvas.render(backend="matplotlib")
    return [(fig.get_subplot(r + 1, c + 1), axes[r][c]) for r in (0, 1) for c in (0, 1)]


@pytest.mark.parametrize("cell", [0, 1, 2, 3])
@pytest.mark.parametrize("sharey", [True, "row", "col", False])
@pytest.mark.parametrize("sharex", [True, "row", "col", False])
def test_shared_axes_have_the_scale_set_in_any_cell(sharex, sharey, cell):
    canvas, cells = _grid(sharex, sharey)
    cells[cell].set_xscale("log")
    cells[cell].set_yscale("log")
    cells[cell].set_xlim(2, 5)
    cells[cell].set_ylim(3, 50)

    for drawn, ax in _plotly_and_matplotlib(canvas):
        assert (drawn.xaxis.type or "linear") == ax.get_xscale()
        assert (drawn.yaxis.type or "linear") == ax.get_yscale()
        _assert_as_matplotlib(drawn.xaxis, ax.get_xlim())
        _assert_as_matplotlib(drawn.yaxis, ax.get_ylim())
    scales = [(ax._xaxis_scale, ax._yaxis_scale) for ax in cells]
    assert scales.count((None, None)) == 3  # the subplots themselves stay as they are


@pytest.mark.parametrize("scales", [("log", "linear"), ("linear", "log")])
def test_the_last_scale_of_a_shared_axis_wins(scales):
    canvas, cells = _grid(False, True)
    cells[0].set_yscale(scales[0])
    cells[2].set_yscale(scales[1])

    for drawn, ax in _plotly_and_matplotlib(canvas):
        assert (drawn.yaxis.type or "linear") == ax.get_yscale() == scales[1]


@pytest.mark.parametrize("setting", ["scale", "limits"])
def test_a_twin_is_drawn_after_all_cells(setting):
    canvas, cells = _grid(True, True)
    twin = canvas.twinx(0, 0)
    twin.plot([1, 10], [5, 6])
    if setting == "scale":
        twin.set_xscale("log")
        cells[3].set_xscale("linear")
        twin.set_yscale("log")  # its y axis is not shared
    else:
        twin.set_xlim(2, 5)
        cells[3].set_xlim(3, 9)
        twin.set_ylim(5, 5.5)

    for drawn, ax in _plotly_and_matplotlib(canvas):
        assert (drawn.xaxis.type or "linear") == ax.get_xscale()
        assert (drawn.yaxis.type or "linear") == ax.get_yscale() == "linear"
        _assert_as_matplotlib(drawn.xaxis, ax.get_xlim())
        _assert_as_matplotlib(drawn.yaxis, ax.get_ylim())
    twin_axis = canvas.get_plotly_fig().get_subplot(1, 1, secondary_y=True).yaxis
    twin_ax = canvas._matplotlib_twin_axes[0, 0]
    assert (twin_axis.type or "linear") == twin_ax.get_yscale()
    _assert_as_matplotlib(twin_axis, twin_ax.get_ylim())


def test_data_and_limits_of_all_cells_follow_a_shared_symlog_axis():
    canvas, (first, second) = Canvas.subplots(ncols=2, sharey=True)
    first.set_yscale("symlog")
    second.plot([0, 1], [0, 99])
    second.set_ylim(0, 9)

    fig = canvas.get_plotly_fig()
    np.testing.assert_allclose(fig.data[0].y, [0, 2])
    assert _ends(fig.layout.yaxis) == _ends(fig.layout.yaxis2) == [0, 1]


def test_limits_of_a_twin_follow_a_shared_symlog_axis():
    canvas, ax = Canvas.subplots()
    ax.set_xscale("symlog")
    canvas.twinx(0, 0).set_xlim(0, 99)
    assert _ends(canvas.get_plotly_fig().layout.xaxis) == [0, 2]


def test_texts_and_arrows_follow_the_scale_of_another_cell():
    canvas, (first, second) = Canvas.subplots(ncols=2, sharey=True)
    first.set_yscale("log")
    second.text(5, 100, "t")
    second.arrow(1, 10, 0, 990)

    text, arrow = canvas.get_plotly_fig().layout.annotations
    assert (text.x, text.y, text.yref) == (5, 2, "y2")
    assert (arrow.ay, arrow.y) == (1, 3)


def test_the_hover_area_of_a_span_uses_the_limits_of_another_cell():
    canvas, (first, second) = Canvas.subplots(ncols=2, sharey=True)
    second.set_ylim(1, 100)
    second.set_yscale("log")
    first.axvspan(1, 2, ymin=0.5, ymax=1, hover="region")

    (area,) = canvas.get_plotly_fig().data
    np.testing.assert_allclose([min(area.y), max(area.y)], [10, 100])


def test_bar_labels_follow_the_direction_of_another_cell():
    canvas, (first, second) = Canvas.subplots(ncols=2, sharey=True)
    first.bar([1], [3])
    first.bar_label()
    second.invert_yaxis()
    (note,) = canvas.get_plotly_fig().layout.annotations
    assert note.yanchor == "top"


def test_an_empty_cell_has_the_scale_of_the_axis_it_shares():
    """Plotly does not match the ranges of a log and a linear axis."""
    canvas = Canvas(ncols=3, sharey=True)
    for col in (1, 2):
        canvas.add_subplot(row=0, col=col).plot([0, 1], [1, 10 * col])
    canvas.set_yscale("log", row=0, col=1)

    layout = canvas.get_plotly_fig().layout
    assert [a.type for a in (layout.yaxis, layout.yaxis2, layout.yaxis3)] == ["log"] * 3


def test_a_sloped_axline_is_refused_when_another_cell_sets_a_log_scale():
    canvas, (first, second) = Canvas.subplots(ncols=2, sharey=True)
    first.axline((1, 1), slope=1)
    second.set_yscale("log")
    with pytest.raises(TypeError, match="non-linear"):
        canvas.get_plotly_fig()


def test_web_figures_keep_the_limits():
    canvas, ax = Canvas.subplots()
    ax.plot([1, 10], [1, 10])
    ax.set_xlim(left=2)
    ax.set_yscale("log")
    ax.invert_yaxis()

    layout = json.loads(canvas.to_json())["layout"]
    assert "range" not in layout["xaxis"]
    assert layout["xaxis"]["autorange"] is True
    assert layout["xaxis"]["autorangeoptions"] == {"minallowed": 2}
    assert layout["yaxis"]["autorange"] == "reversed"


def test_plain_axes_give_no_warning():
    canvas, ax = Canvas.subplots()
    ax.loglog([1, 10], [1, 10])
    ax.set_xlim(1, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layout = canvas.get_plotly_fig().layout
    assert layout.xaxis.range == (0, 1)


def test_a_span_beside_a_limit_that_is_left_out_has_no_hover_area():
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [1, 100])
    ax.set_yscale("log")
    ax.set_ylim(0, 100)
    ax.axvspan(0.2, 0.5, hover="region")

    with pytest.warns(UserWarning, match="not on a log axis"):
        assert len(canvas.get_plotly_fig().data) == 1
