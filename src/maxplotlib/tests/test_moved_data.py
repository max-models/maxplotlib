"""``xshift``, ``yshift``, ``xscale`` and ``yscale`` move everything in data units.

A canvas with them, limits included, must give the picture of the same canvas without them;
only the numbers on the axes differ. Matplotlib is compared by its pixels, Plotly by the
places in its figure.
"""

import re
from pathlib import Path
from unittest.mock import MagicMock

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.tri import Triangulation

import maxplotlib.subfigure.line_plot as line_plot
from maxplotlib import Canvas

X = np.array([1.0, 2.0, 3.0, 5.0])
Y = np.array([2.0, 5.0, 3.0, 4.0])
GRID_X, GRID_Y = np.arange(1.0, 6.0), np.arange(1.0, 5.0)
FIELD = np.add.outer(GRID_Y**2, 3 * GRID_X)
POINTS_X = np.array([1.0, 4.0, 5.0, 2.0, 3.0, 1.5])
POINTS_Y = np.array([1.0, 1.5, 4.0, 5.0, 3.0, 2.8])
SAMPLES = [np.array([1.0, 2.0, 2.5, 4.0, 5.5]), np.array([2.0, 3.0, 3.5, 5.0])]
ARROW = dict(arrowstyle="->")

MOVE = dict(xshift=1.0, xscale=2.0, yshift=-3.0, yscale=10.0)
LIMITS = dict(xlim=(-0.5, 7.0), ylim=(-1.0, 8.0))

# name: (draw, the settings of the canvas that apply)
XY = tuple(MOVE)
NOT_Y = ("xshift", "xscale")  # counts and rows stay
CASES = {
    "plot": (lambda ax: ax.plot(X, Y, "o-"), XY),
    "scatter": (lambda ax: ax.scatter(X, Y), XY),
    "step": (lambda ax: ax.step(X, Y), XY),
    "errorbar": (
        lambda ax: ax.errorbar(X, Y, yerr=0.5, xerr=[X / 9, X / 5], marker="o"),
        XY,
    ),
    # bars stand at 0
    "bar": (
        lambda ax: ax.bar(X, Y, bottom=[0, 1, 0, 2], width=0.5, yerr=0.3),
        (*NOT_Y, "yscale"),
    ),
    "bar of the default width": (lambda ax: ax.bar(X, Y), (*NOT_Y, "yscale")),
    "barh": (
        lambda ax: ax.barh(X, Y, left=1, height=0.5, xerr=0.3),
        ("xscale", "yshift", "yscale"),
    ),
    "broken_barh": (lambda ax: ax.broken_barh([(1, 2), (4, 1)], (2, 3)), XY),
    "hist": (lambda ax: ax.hist([1, 2, 2, 3, 5], bins=[1, 2, 3, 4, 5, 6]), NOT_Y),
    "hist with a range": (lambda ax: ax.hist(X, bins=5, range=(0, 6)), NOT_Y),
    "hist of several datasets": (
        lambda ax: ax.hist([[1, 2, 2], [3, 5]], bins=[1, 2, 3, 6]),
        NOT_Y,
    ),
    "hist, step": (lambda ax: ax.hist(X, bins=4, histtype="step"), NOT_Y),
    "gantt": (lambda ax: ax.gantt(["a", "b"], [1, 2], [3, 4]), NOT_Y),
    "flame_chart": (
        lambda ax: ax.flame_chart(["a", "b"], [None, 0], [5, 2], [1, 2]),
        NOT_Y,
    ),
    "flame_chart without starts": (
        lambda ax: ax.flame_chart(["a", "b"], [None, 0], [5, 2]),
        NOT_Y,
    ),
    "stairs": (lambda ax: ax.stairs([2, 5, 3], [1, 2, 4, 5], baseline=1), XY),
    "stairs without edges": (lambda ax: ax.stairs([2, 5, 3]), XY),
    "stairs without a baseline": (lambda ax: ax.stairs([2, 5], baseline=None), XY),
    "stem": (lambda ax: ax.stem(X, Y), XY),
    "stem with a bottom": (lambda ax: ax.stem(X, Y, bottom=2), XY),
    "hist along x": (
        lambda ax: ax.hist(X, bins=[1, 2, 3, 6], orientation="horizontal"),
        ("yshift", "yscale"),
    ),
    "hist along x with even bins": (
        lambda ax: ax.hist(X, bins=[1, 3, 5, 7], orientation="horizontal"),
        ("yshift", "yscale"),
    ),
    "stairs along x": (
        lambda ax: ax.stairs([2, 5, 3], [1, 2, 4, 5], orientation="horizontal"),
        XY,
    ),
    "stem along x": (
        lambda ax: ax.stem(X, Y, bottom=1, orientation="horizontal"),
        XY,
    ),
    "stackplot": (lambda ax: ax.stackplot(X, Y / 2, Y / 3), XY),
    "fill_between": (lambda ax: ax.fill_between(X, Y), XY),
    "fill_between arrays": (lambda ax: ax.fill_between(X, Y, Y / 2), XY),
    "fill_betweenx": (lambda ax: ax.fill_betweenx(X, Y, 1), XY),
    "fill_between in parts": (
        lambda ax: ax.fill_between(
            X, Y, 2, where=Y > 2, interpolate=True, step=None, edgecolor="black"
        ),
        XY,
    ),
    "fill_between with steps": (lambda ax: ax.fill_between(X, Y, step="mid"), XY),
    "fill": (lambda ax: ax.fill([1, 5, 3], [1, 2, 5]), XY),
    "hlines": (lambda ax: ax.hlines([1, 2], 1, [3, 5]), XY),
    "vlines": (lambda ax: ax.vlines([1, 2], [0, 1], 5), XY),
    "axhline": (lambda ax: ax.axhline(2, xmin=0.2), XY),
    "axvline": (lambda ax: ax.axvline(2, ymax=0.8), XY),
    "axhspan": (lambda ax: ax.axhspan(2, 3, xmin=0.2), XY),
    "axvspan": (lambda ax: ax.axvspan(2, 3, ymax=0.8), XY),
    "axline with a slope": (lambda ax: ax.axline((1, 2), slope=0.5), XY),
    "axline": (lambda ax: ax.axline((1, 2), (3, 5)), XY),
    "arrow": (
        lambda ax: ax.arrow(1, 1, 3, 4, width=0.2, length_includes_head=True),
        XY,
    ),
    "annotate": (
        lambda ax: ax.annotate("a", (1, 2), xytext=(4, 5), arrowprops=ARROW),
        XY,
    ),
    "annotate at an offset": (
        lambda ax: ax.annotate(
            "a", (3, 2), xytext=(20, 9), textcoords="offset points", arrowprops=ARROW
        ),
        XY,
    ),
    "text": (lambda ax: ax.text(2, 3, "a"), XY),
    "text in the axes": (lambda ax: ax.text(0.5, 0.5, "a", transform="axes"), XY),
    "boxplot": (lambda ax: ax.boxplot(SAMPLES), XY),
    "boxplot along x": (
        lambda ax: ax.boxplot(SAMPLES, vert=False, positions=[1, 4], widths=1),
        XY,
    ),
    "violinplot": (lambda ax: ax.violinplot(SAMPLES), XY),
    "violinplot along x": (lambda ax: ax.violinplot(SAMPLES, vert=False), XY),
    "eventplot": (lambda ax: ax.eventplot([X, Y]), XY),
    "eventplot of one row": (
        lambda ax: ax.eventplot(X, orientation="vertical", lineoffsets=3),
        XY,
    ),
    "contour": (lambda ax: ax.contour(GRID_X, GRID_Y, FIELD), XY),
    "contourf": (lambda ax: ax.contourf(GRID_X, GRID_Y, FIELD), XY),
    "pcolormesh": (lambda ax: ax.pcolormesh(GRID_X, GRID_Y, FIELD), XY),
    "pcolor": (lambda ax: ax.pcolor(GRID_X, GRID_Y, FIELD), XY),
    "pcolorfast": (lambda ax: ax.pcolorfast(GRID_X, GRID_Y, FIELD[1:, 1:]), XY),
    "hexbin": (lambda ax: ax.hexbin(POINTS_X, POINTS_Y, gridsize=4), XY),
    "hexbin with an extent": (
        lambda ax: ax.hexbin(POINTS_X, POINTS_Y, gridsize=4, extent=(0, 6, 1, 6)),
        XY,
    ),
    "quiver with angles": (
        lambda ax: ax.quiver(X, Y, X, Y, angles=np.array([10.0, 20.0, 30.0, 40.0])),
        XY,
    ),
    "imshow": (lambda ax: ax.imshow(FIELD, aspect="auto"), XY),
    "imshow with an extent": (
        lambda ax: ax.imshow(FIELD, aspect="auto", extent=(1, 4, 2, 6), origin="lower"),
        XY,
    ),
    "matshow": (lambda ax: ax.matshow(FIELD, aspect="auto"), XY),
    "spy": (lambda ax: ax.spy(np.eye(4), aspect="auto"), XY),
    "spy with markers": (
        lambda ax: ax.spy(np.eye(4), aspect="auto", markersize=5, origin="lower"),
        XY,
    ),
    "quiver": (lambda ax: ax.quiver(X, Y, [1, 2, 1, 0], [1, 0, 1, 2]), XY),
    "quiver in data units": (
        lambda ax: ax.quiver(
            X, Y, [1, 2, 1, 0], [1, 0, 1, 2], angles="xy", scale_units="xy", scale=1
        ),
        XY,
    ),
    "streamplot": (
        # Matplotlib puts the heads at half the length of a line in data units
        lambda ax: ax.streamplot(GRID_X, GRID_Y, FIELD, FIELD[::-1], arrowstyle="-"),
        XY,
    ),
    "streamplot from points": (
        lambda ax: ax.streamplot(
            GRID_X,
            GRID_Y,
            FIELD,
            FIELD[::-1],
            start_points=[(2, 2), (3, 3)],
            arrowstyle="-",
        ),
        XY,
    ),
    "triplot": (lambda ax: ax.triplot(POINTS_X, POINTS_Y), XY),
    "tripcolor": (lambda ax: ax.tripcolor(POINTS_X, POINTS_Y, POINTS_X), XY),
    "tricontour": (lambda ax: ax.tricontour(POINTS_X, POINTS_Y, POINTS_X), XY),
    "tricontourf": (lambda ax: ax.tricontourf(POINTS_X, POINTS_Y, POINTS_X), XY),
    "patch": (lambda ax: ax.add_patch(mpatches.Circle((3, 3), 2)), XY),
    "patch, turned": (
        lambda ax: ax.add_patch(mpatches.Rectangle((3, 3), 2, 1, angle=30)),
        XY,
    ),
}
# What has no place in the data, or is an artist of an imported figure
NOT_MOVED = {"pie", "table", "colorbar", "matplotlib_artist"}


def _canvas(draw, limits=LIMITS, **move):
    canvas = Canvas()
    ax = canvas.add_subplot(**move)
    draw(ax)
    ax.set(**limits)
    return canvas


def _case(name):
    draw, settings = CASES[name]
    return draw, {setting: MOVE[setting] for setting in settings}


def _pixels(canvas, hide_ticks=True):
    fig, axes = canvas.get_matplotlib_figaxs()
    if hide_ticks:
        axes[0][0].tick_params(
            **dict.fromkeys(("labelleft", "labelbottom", "labeltop"), False),
            **dict.fromkeys(("left", "bottom", "top", "right"), False),
        )
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    plt.close(fig)
    return pixels


def _values(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _places(fig):
    """All x and all y in data units of a Plotly figure, one array per object."""
    xs, ys = [], []
    stacks = {}  # the top of the traces drawn on each other

    def add(x, y):
        xs.append(np.asarray(x, dtype=float))
        ys.append(np.asarray(y, dtype=float))

    for trace in fig.data:
        if trace.type == "bar":
            sides = {"v": ("x", "y"), "h": ("y", "x")}[trace.orientation or "v"]
            across, length = (_values(getattr(trace, side)) for side in sides)
            base = 0 if trace.base is None else np.asarray(trace.base, dtype=float)
            half = (0.8 if trace.width is None else trace.width) / 2
            corners = {
                sides[0]: np.concatenate([across - half, across + half]),
                sides[1]: np.concatenate(np.broadcast_arrays(base, base + length)),
            }
            add(corners["x"], corners["y"])
        elif trace.type == "box":
            stats = [trace.q1, trace.median, trace.q3, trace.lowerfence]
            stats = np.ravel([*stats, trace.upperfence])
            if trace.orientation == "h":
                half = np.array([-0.5, 0.5]) * trace.width
                add(stats, trace.y[0] + half)
            else:
                half = np.array([-0.5, 0.5]) * trace.width
                add(trace.x[0] + half, stats)
        elif trace.type in ("heatmap", "image", "contour") and trace.x is None:
            rows, columns = np.shape(trace.z)[:2]
            add(
                trace.x0 + trace.dx * np.arange(-0.5, columns),
                trace.y0 + trace.dy * np.arange(-0.5, rows),
            )
        else:
            x, y = _values(trace.x), _values(trace.y)
            if trace.type != "scatter" and trace.type != "violin":
                pass
            elif trace.type == "scatter" and trace.stackgroup:
                y = stacks[trace.stackgroup] = stacks.get(trace.stackgroup, 0) + y
                if (
                    trace.fillcolor == "rgba(0,0,0,0)"
                ):  # not seen: the others stand on it
                    continue
            elif trace.type == "violin":
                half = np.array([[-0.5], [0.5]]) * trace.width
                if trace.orientation == "h":
                    y = (y + half).ravel()
                else:
                    x = (x + half).ravel()
            elif trace.error_x.array is not None:
                x = np.concatenate(
                    [x, x + trace.error_x.array, x - trace.error_x.arrayminus]
                )
                y = np.concatenate([y, y + trace.error_y.array])
            add(x, y)
    for shape in fig.layout.shapes:
        if shape.type == "path":
            numbers = [float(n) for n in re.findall(r"[-+.\de]+", shape.path)]
            add(numbers[::2], numbers[1::2])
        else:
            in_data = [getattr(shape, f"{a}ref")[-6:] != "domain" for a in "xy"]
            add(
                [shape.x0, shape.x1] if in_data[0] else [],
                [shape.y0, shape.y1] if in_data[1] else [],
            )
    for note in fig.layout.annotations:
        if "domain" not in note.xref:
            add([note.x], [note.y])
        if note.axref not in (None, "pixel"):
            add([note.ax], [note.ay])
    for axis, values in ((fig.layout.xaxis, xs), (fig.layout.yaxis, ys)):
        values.append(np.asarray(axis.range, dtype=float))
    return np.concatenate(xs), np.concatenate(ys)


def _moved(values, axis, move):
    shift, scale = move.get(f"{axis}shift", 0), move.get(f"{axis}scale", 1)
    return (values + shift) * scale


def test_every_kind_of_plot_is_here():
    source = Path(line_plot.__file__).read_text()
    kinds = set(re.findall(r'"plot_type": "(\w+)"', source))
    assert len(kinds) > 40
    tested = {re.split("[ ,]", name)[0] for name in CASES}
    assert kinds - NOT_MOVED == tested


@pytest.mark.parametrize(
    "name",
    CASES,
)
def test_matplotlib_draws_the_same_picture(name):
    draw, move = _case(name)

    plain = _pixels(_canvas(draw))
    moved = _pixels(_canvas(draw, **move))

    empty = _pixels(_canvas(lambda ax: None))
    assert (plain != empty).any()
    # rounding can move an edge by less than a pixel
    differs = np.abs(moved - plain).max(axis=-1) > 40
    assert differs.sum() <= 0.02 * (plain != empty).any(axis=-1).sum()


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("name", CASES)
def test_plotly_moves_every_place(name, direction):
    draw, move = _case(name)
    if direction < 0:
        if name.startswith(("hist", "streamplot")):
            pytest.skip("other bins and other streamlines")
        move["xscale"] *= -1

    plain = _places(_canvas(draw).get_plotly_fig())
    moved = _places(_canvas(draw, **move).get_plotly_fig())

    for axis, before, after in zip("xy", plain, moved, strict=True):
        expected = _moved(before, axis, move)
        if direction < 0:  # the corners of an object can come in another order
            expected, after = (np.unique(v.round(6)) for v in (expected, after))
        np.testing.assert_allclose(after, expected, atol=1e-9)


@pytest.mark.parametrize(
    "limits",
    [
        dict(xlim=(0, 6), ylim=(1, 8)),
        dict(xlim=(0, None), ylim=(None, 8)),
        dict(axis=[0, 6, 1, 8]),
        dict(axis=dict(xmin=0, ymax=8)),
    ],
    ids=["both ends", "one end", "axis", "axis by name"],
)
def test_limits_and_ticks_mean_the_same_in_both_backends(limits):
    canvas = Canvas()
    ax = canvas.add_subplot(**MOVE)
    ax.plot(X, Y)
    axis = limits.pop("axis", None)
    if isinstance(axis, dict):
        ax.axis(**axis)
    elif axis:
        ax.axis(axis)
    ax.set(**limits)
    ax.set_xticks([1, 3], ["one", "three"])
    ax.set_yticks([2, 4])

    layout = canvas.get_plotly_fig().layout
    fig, axes = canvas.get_matplotlib_figaxs()
    plt.close(fig)

    assert layout.xaxis.tickvals == tuple(axes[0][0].get_xticks()) == (4, 8)
    assert layout.yaxis.tickvals == tuple(axes[0][0].get_yticks()) == (-10, 10)
    assert axes[0][0].get_xlim()[0] == 2
    assert axes[0][0].get_ylim()[1] == 50
    for axis, drawn in (
        (layout.xaxis, axes[0][0].get_xlim()),
        (layout.yaxis, axes[0][0].get_ylim()),
    ):
        options = axis.autorangeoptions
        ends = axis.range or (options.minallowed, options.maxallowed)
        assert ends[0] in (None, drawn[0]) and ends[1] in (None, drawn[1])
        assert ends != (None, None)


def test_a_sloped_axline_spans_the_moved_data():
    canvas = Canvas()
    ax = canvas.add_subplot(**MOVE)
    ax.stem(X, Y)
    ax.axline((1, 2), slope=0.5)

    fig = canvas.get_plotly_fig()
    left, right = fig.layout.xaxis.range
    bottom, top = fig.layout.yaxis.range
    assert left < 4 < 12 < right  # 1 to 5
    assert bottom < -30 < 20 < top  # the bottom of the stems, 0, to 5


@pytest.mark.parametrize("kind", ["dates", "names"])
def test_an_axis_that_is_not_moved_takes_other_data(kind):
    x = {
        "dates": np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
        "names": ["a", "b"],
    }[kind]
    canvas = Canvas()
    ax = canvas.add_subplot(yshift=1.0, yscale=10.0)
    ax.plot(x, [1, 2])
    ax.bar(x, [1, 2])
    ax.scatter(x, [1, 2])

    line = canvas.get_plotly_fig().data[0]
    assert list(line.y) == [20, 30] and str(line.x[0]) == str(np.asarray(x)[0])
    fig, axes = canvas.get_matplotlib_figaxs()
    assert list(axes[0][0].lines[0].get_ydata()) == [20, 30]
    fig.canvas.draw()
    plt.close(fig)


def test_the_automatic_limits_move_with_the_data():
    for name in ("stackplot", "boxplot", "boxplot along x", "arrow", "fill_between"):
        draw, move = _case(name)
        limits = []
        for settings in ({}, move):
            canvas = _canvas(draw, {}, **settings)
            fig, axes = canvas.get_matplotlib_figaxs()
            limits.append([axes[0][0].get_xlim(), axes[0][0].get_ylim()])
            plt.close(fig)
        plain, moved = limits
        for axis, before, after in zip("xy", plain, moved, strict=True):
            np.testing.assert_allclose(
                after, _moved(np.array(before), axis, move), err_msg=name
            )


def test_the_triangles_are_those_of_the_data():
    x, y = np.random.default_rng(1).random((2, 12))

    def edges(x):
        return set(map(tuple, np.sort(Triangulation(x, y).edges).tolist()))

    assert edges(x) != edges(100 * x)
    drawn = []
    for move in ({}, dict(xscale=100.0)):
        canvas = _canvas(lambda ax: ax.triplot(x, y), {}, **move)
        fig, axes = canvas.get_matplotlib_figaxs()
        plt.close(fig)
        drawn.append(axes[0][0].lines[0].get_xydata())
    np.testing.assert_allclose(drawn[1], drawn[0] * [100, 1])


def test_a_streamplot_with_a_negative_scale():
    canvas = _canvas(CASES["streamplot"][0], {}, xscale=-1.0, yscale=-2.0)
    x, y = (_values(np.concatenate([t[a] for t in canvas.get_plotly_fig().data]))
            for a in "xy")  # fmt: skip
    assert -5 <= x.min() < x.max() <= -1
    assert -8 <= y.min() < y.max() <= -2


def test_labels_of_bars_stand_on_the_bars():
    canvas = Canvas()
    ax = canvas.add_subplot(yshift=5.0, yscale=2.0)
    ax.bar([1, 2], [3, 4], bottom=1)
    ax.bar_label()

    notes = canvas.get_plotly_fig().layout.annotations
    assert [(note.y, note.text) for note in notes] == [(8, "6"), (10, "8")]


def test_the_data_of_the_canvas_stay():
    canvas = Canvas()
    ax = canvas.add_subplot(**MOVE)
    ax.boxplot(SAMPLES)
    ax.bar(X, Y, bottom=1)
    first = canvas.get_plotly_fig().to_json()
    _pixels(canvas)
    assert canvas.get_plotly_fig().to_json() == first


def test_plotext_draws_the_moved_data():
    canvas = Canvas()
    ax = canvas.add_subplot(xscale=100.0, yshift=1000.0)
    ax.plot([1, 2], [1, 2])
    ax.set_xlim(0, 3)
    assert ax._plotext_ranges() == (0, 300, 1001, 1002)
    assert canvas.plot_plotext() is not None


def test_plotext_has_the_same_bars_on_a_scaled_axis():
    widths = []
    for move in ({}, dict(xscale=100.0)):
        canvas = _canvas(lambda ax: ax.bar(X, Y, width=0.5), {}, **move)
        terminal = MagicMock()
        canvas[0, 0].plot_plotext(terminal)
        widths.append(terminal.bar.call_args.kwargs["width"])
    assert widths == [0.5, 0.5]


def test_plotext_refuses_to_move_an_image():
    canvas = _canvas(lambda ax: ax.imshow(FIELD), {}, xscale=2.0)
    with pytest.raises(NotImplementedError, match="cannot shift or scale"):
        canvas.plot_plotext()


def test_a_hexbin_with_a_negative_scale():
    _pixels(_canvas(CASES["hexbin with an extent"][0], {}, xscale=-2.0))


def test_a_twin_has_its_own_shift_and_scale():
    canvas = Canvas()
    ax = canvas.add_subplot(yshift=1.0, yscale=10.0)
    ax.plot(X, Y)
    twin = canvas.twinx()
    twin.plot(X, Y)
    twin.set_ylim(0, 6)

    fig = canvas.get_plotly_fig()
    _, _ = canvas.get_matplotlib_figaxs()
    drawn = canvas.twinx_axes[0, 0]
    np.testing.assert_allclose(fig.data[0].y, (Y + 1) * 10)
    np.testing.assert_allclose(fig.data[1].y, Y)
    np.testing.assert_allclose(drawn.lines[0].get_ydata(), Y)
    assert fig.layout.yaxis2.range == drawn.get_ylim() == (0, 6)
    plt.close("all")


def test_tikz_has_the_moved_shapes():
    def draw(ax):
        ax.stackplot(X, Y / 2, Y / 3)
        ax.arrow(1, 1, 3, 4, width=0.2)
        ax.add_patch(mpatches.Rectangle((3, 3), 2, 1))

    plain, moved = (
        [
            np.array(re.findall(r"\(([-\d.]+),([-\d.]+)\)", row), dtype=float)
            for row in _canvas(draw, **move)
            .plot_tikzfigure()
            .generate_tikz()
            .split("\n")
            if "coordinates" in row
        ]
        for move in ({}, MOVE)
    )
    assert len(plain) == 4
    for before, after in zip(plain, moved, strict=True):
        np.testing.assert_allclose(after, (before + [1, -3]) * [2, 10], atol=1e-2)


def test_the_labels_of_a_flame_chart_do_not_depend_on_where_it_starts():
    def labels(start):
        canvas, ax = Canvas.subplots()
        ax.flame_chart(["a", "b"], [None, 0], [5, 0.2], [start, start])
        return [note.text for note in canvas.get_plotly_fig().layout.annotations]

    assert labels(0) == labels(1000) == ["a"]
