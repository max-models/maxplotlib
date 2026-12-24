"""Shapes and annotations of the Plotly backend lie on the axes of their own subplot."""

import json
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

CELLS = [(0, 0), (0, 1), (1, 0), (1, 1)]
SPANS = {
    "axhline": (lambda ax, **kw: ax.axhline(0.5, **kw), "x"),
    "axvline": (lambda ax, **kw: ax.axvline(0.5, **kw), "y"),
    "axhspan": (lambda ax, **kw: ax.axhspan(0.2, 0.5, **kw), "x"),
    "axvspan": (lambda ax, **kw: ax.axvspan(0.2, 0.5, **kw), "y"),
}


def _bar_label(ax):
    ax.bar([0, 1], [1, 2])
    ax.bar_label(fmt="{x}")


def _barh_label(ax):
    ax.barh([0, 1], [1, 2])
    ax.bar_label(fmt="{x}")


# what is drawn, and whether it refers to the values ("") or the domain of each axis
DRAWN = {
    **{
        name: (draw, ("domain", "") if domain == "x" else ("", "domain"))
        for name, (draw, domain) in SPANS.items()
    },
    "axline": (lambda ax: ax.axline((0, 0), slope=1), ("", "")),
    "axline level": (lambda ax: ax.axline((0, 1), slope=0), ("domain", "")),
    "axline upright": (lambda ax: ax.axline((1, 0), (1, 1)), ("", "domain")),
    "hlines": (lambda ax: ax.hlines([0.2, 0.5], 0, 1), ("", "")),
    "vlines": (lambda ax: ax.vlines([0.2, 0.5], 0, 1), ("", "")),
    "eventplot": (lambda ax: ax.eventplot([0.2, 0.5]), ("", "")),
    "arrow": (lambda ax: ax.arrow(0, 0, 1, 1), ("", "")),
    "quiver": (lambda ax: ax.quiver([0], [0], [1], [1]), ("", "")),
    "annotate": (lambda ax: ax.annotate("t", (0, 0)), ("", "")),
    "annotate from": (
        lambda ax: ax.annotate("t", (0, 0), xytext=(1, 1), arrowprops={}),
        ("", ""),
    ),
    "text": (lambda ax: ax.text(0.1, 0.1, "t"), ("", "")),
    "text in axes": (
        lambda ax: ax.text(0.1, 0.1, "t", transform="axes"),
        ("domain", "domain"),
    ),
    "bar_label": (_bar_label, ("", "")),
    "barh_label": (_barh_label, ("", "")),
    "flame_chart": (
        lambda ax: ax.flame_chart(["a", "b"], [None, 0], [2, 1]),
        ("", ""),
    ),
    "rectangle": (
        lambda ax: ax.add_patch(mpatches.Rectangle((0, 0), 1, 1)),
        ("", ""),
    ),
    "circle": (lambda ax: ax.add_patch(mpatches.Circle((0, 0), 1)), ("", "")),
    "ellipse": (lambda ax: ax.add_patch(mpatches.Ellipse((0, 0), 2, 1)), ("", "")),
    "polygon": (
        lambda ax: ax.add_patch(mpatches.Polygon([(0, 0), (1, 0), (1, 1)])),
        ("", ""),
    ),
}

# the arrows whose tail is a point of the data; every other object has no such tail
DATA_TAILS = {"arrow", "quiver", "annotate from"}


def _objects(fig):
    return [*fig.layout.shapes, *fig.layout.annotations]


def _assert_on_axes_of(fig, trace_name, method):
    _, domains = DRAWN[method]
    (trace,) = [trace for trace in fig.data if trace.name == trace_name]
    axes = trace.xaxis or "x", trace.yaxis or "y"
    expected = tuple(f"{a} {d}".strip() for a, d in zip(axes, domains, strict=True))
    objects = _objects(fig)
    assert objects
    for item in objects:
        assert (item.xref, item.yref) == expected
        tail = getattr(item, "axref", None), getattr(item, "ayref", None)
        assert tail == (axes if method in DATA_TAILS else (None, None))


def _grid(**subplots):
    """A 2x2 grid with one trace in each cell, named by its cell."""
    canvas, rows = Canvas.subplots(nrows=2, ncols=2, **subplots)
    axes = {(row, col): rows[row][col] for row, col in CELLS}
    for cell in CELLS:
        axes[cell].plot([0, 1], [0, 1], label=f"trace {cell}")
    return canvas, axes


@pytest.mark.parametrize("cell", CELLS, ids=str)
@pytest.mark.parametrize("method", DRAWN)
def test_objects_lie_on_the_axes_of_their_cell(method, cell):
    draw, _ = DRAWN[method]
    canvas, axes = _grid()
    draw(axes[cell])

    _assert_on_axes_of(canvas.get_plotly_fig(), f"trace {cell}", method)


@pytest.mark.parametrize("cell", CELLS, ids=str)
@pytest.mark.parametrize("method", DRAWN)
def test_a_twin_in_the_first_cell_does_not_move_the_objects(method, cell):
    draw, _ = DRAWN[method]
    canvas, axes = _grid()
    canvas.twinx(0, 0).plot([0, 1], [0, 100], label="twin")
    draw(axes[cell])

    _assert_on_axes_of(canvas.get_plotly_fig(), f"trace {cell}", method)


@pytest.mark.parametrize("cell", [(0, 0), (1, 1)], ids=str)
@pytest.mark.parametrize("method", DRAWN)
def test_objects_of_a_twin_lie_on_its_own_axis(method, cell):
    draw, _ = DRAWN[method]
    canvas, _ = _grid()
    twin = canvas.twinx(*cell)
    twin.plot([0, 1], [0, 100], label="twin")
    draw(twin)

    _assert_on_axes_of(canvas.get_plotly_fig(), "twin", method)


@pytest.mark.parametrize("method", DRAWN)
def test_shared_axes_keep_the_objects_in_their_cell(method):
    draw, _ = DRAWN[method]
    canvas, axes = _grid(sharex=True, sharey=True)
    draw(axes[1, 0])

    _assert_on_axes_of(canvas.get_plotly_fig(), "trace (1, 0)", method)


@pytest.mark.parametrize("first", ["pie", "empty"])
def test_a_first_cell_without_a_trace_on_axes(first):
    canvas = Canvas(ncols=2)
    if first == "pie":
        canvas.add_subplot(row=0, col=0).pie([1, 2])
    ax = canvas.add_subplot(row=0, col=1)
    ax.plot([0, 1], [0, 1], label="trace")
    ax.arrow(0, 0, 1, 1)

    _assert_on_axes_of(canvas.get_plotly_fig(), "trace", "arrow")


@pytest.mark.parametrize("twin", [False, True])
def test_text_in_figure_coordinates_stays_on_the_paper(twin):
    canvas, axes = _grid()
    ax = canvas.twinx(1, 1) if twin else axes[1, 1]
    ax.text(0.1, 0.1, "t", transform="figure")

    (text,) = canvas.get_plotly_fig().layout.annotations
    assert (text.xref, text.yref) == ("paper", "paper")


@pytest.mark.parametrize(
    "limits", [{}, {"min": 0.2, "max": 0.7}, {"max": 0.4}], ids=str
)
@pytest.mark.parametrize("method", SPANS)
def test_spans_cover_the_fractions_of_matplotlib(method, limits):
    draw, axis = SPANS[method]
    limits = {f"{axis}{end}": value for end, value in limits.items()}
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [0, 1])
    draw(ax, **limits)

    (shape,) = canvas.get_plotly_fig().layout.shapes
    drawn = sorted([shape[f"{axis}0"], shape[f"{axis}1"]])

    _, mpl_axes = canvas.render(backend="matplotlib")
    mpl_ax = mpl_axes[0][0]
    artist = mpl_ax.patches[0] if mpl_ax.patches else mpl_ax.lines[-1]
    points = artist.get_path().vertices
    if mpl_ax.patches:
        points = artist.get_patch_transform().transform(points)
    along = points[:, 0 if axis == "x" else 1]
    np.testing.assert_allclose(drawn, [along.min(), along.max()])


def test_quiver_starts_at_its_points_in_data_coordinates():
    canvas, ax = Canvas.subplots()
    ax.quiver([1, 2], [3, 4], [0.5, 1], [0, 2])

    arrows = canvas.get_plotly_fig().layout.annotations
    assert [(a.ax, a.ay, a.x, a.y) for a in arrows] == [(1, 3, 1.5, 3), (2, 4, 3, 6)]
    assert {(a.axref, a.ayref, a.text) for a in arrows} == {("x", "y", "")}


def test_an_annotation_with_its_text_at_an_offset_keeps_a_tail_in_pixels():
    canvas, axes = _grid()
    axes[1, 1].annotate("t", (0, 0), (0, 30), textcoords="offset points", arrowprops={})

    (note,) = canvas.get_plotly_fig().layout.annotations
    assert (note.ax, note.ay, note.axref, note.ayref) == (0, -30, None, None)


@pytest.mark.parametrize(
    ("scale", "expected"), [("linear", [25.75, 50.5]), ("log", [10**0.5, 10])]
)
@pytest.mark.parametrize("method", ["axhspan", "axvspan"])
def test_the_hover_area_of_a_span_covers_the_span(method, scale, expected):
    draw, axis = SPANS[method]
    canvas, axes = _grid()
    ax = axes[0, 1]
    getattr(ax, f"set_{axis}scale")(scale)
    getattr(ax, f"set_{axis}lim")(1, 100)
    draw(ax, hover="region", **{f"{axis}min": 0.25, f"{axis}max": 0.5})

    fig = canvas.get_plotly_fig()
    (area,) = [trace for trace in fig.data if trace.hovertext == "region"]
    np.testing.assert_allclose([min(area[axis]), max(area[axis])], expected)
    across = area["y" if axis == "x" else "x"]
    np.testing.assert_allclose([min(across), max(across)], [0.2, 0.5])


def test_a_span_without_limits_has_no_hover_area():
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_ylim(bottom=0)
    ax.axvspan(0.2, 0.5, hover="region")

    assert len(canvas.get_plotly_fig().data) == 1


def test_equal_axes_after_a_twin_refer_to_their_own_x_axis():
    canvas, axes = _grid()
    canvas.twinx(0, 0).plot([0, 1], [0, 100])
    axes[0, 1].set_aspect("equal")

    fig = canvas.get_plotly_fig()
    (trace,) = [trace for trace in fig.data if trace.name == "trace (0, 1)"]
    y_axis = fig.layout[trace.yaxis.replace("y", "yaxis")]
    assert y_axis.scaleanchor == trace.xaxis


def test_web_figures_keep_the_references():
    canvas, axes = _grid()
    twin = canvas.twinx(0, 0)
    twin.plot([0, 1], [0, 100], label="twin")
    twin.axhline(3)
    axes[1, 1].axvline(0.5)
    axes[1, 1].quiver([0], [0], [1], [1])

    figure = json.loads(canvas.to_json())
    axes_of = {t.get("name"): (t["xaxis"], t["yaxis"]) for t in figure["data"]}
    x, y = axes_of["trace (1, 1)"]
    twin_x, twin_y = axes_of["twin"]
    layout = figure["layout"]
    assert [(s["xref"], s["yref"]) for s in layout["shapes"]] == [
        (f"{twin_x} domain", twin_y),
        (x, f"{y} domain"),
    ]
    (arrow,) = layout["annotations"]
    assert [arrow[key] for key in ("xref", "yref", "axref", "ayref")] == [x, y] * 2


# --- patches ----------------------------------------------------------------------

PATCHES = {
    "circle": lambda: mpatches.Circle((5, 6), 2),
    "ellipse": lambda: mpatches.Ellipse((5, 6), 4, 1),
    "turned ellipse": lambda: mpatches.Ellipse((5, 6), 4, 1, angle=30),
    "rectangle": lambda: mpatches.Rectangle((5, 6), 4, -1),
    "turned rectangle": lambda: mpatches.Rectangle((5, 6), 4, 1, angle=30),
    "polygon": lambda: mpatches.Polygon([(1, 2), (4, 3), (2, 7)]),
}


def _corners(shape):
    """The corners of a drawn shape, which must be made of straight lines."""
    if shape.type == "rect":
        x0, y0, x1, y1 = shape.x0, shape.y0, shape.x1, shape.y1
        return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    assert re.fullmatch(r"M [^A-Z]+( L [^A-Z]+)* Z", shape.path)
    points = re.findall(r"[ML] (\S+),(\S+)", shape.path)
    return np.array(points, dtype=float)


def _area(points):
    x, y = np.transpose(points)
    return abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2


def _matplotlib_outline(patch):
    """Matplotlib's outline with its curves split into short lines."""
    path = patch.get_path().transformed(patch.get_patch_transform())
    scaled = path.transformed(matplotlib.transforms.Affine2D().scale(1000))
    (outline,) = scaled.to_polygons()
    return outline[:-1] / 1000


@pytest.mark.parametrize("name", PATCHES)
def test_patches_have_the_outline_of_matplotlib(name):
    canvas, ax = Canvas.subplots()
    ax.add_patch(PATCHES[name]())

    (shape,) = canvas.get_plotly_fig().layout.shapes
    corners, expected = _corners(shape), _matplotlib_outline(PATCHES[name]())
    for bound in (np.min, np.max):
        np.testing.assert_allclose(
            bound(corners, axis=0), bound(expected, axis=0), rtol=1e-3
        )
    assert _area(corners) == pytest.approx(_area(expected), rel=1e-3)
    if name in ("circle", "ellipse", "turned ellipse"):
        path = matplotlib.path.Path(expected)
        offsets = corners - [5, 6]
        assert path.contains_points([5, 6] + 0.99 * offsets).all()
        assert not path.contains_points([5, 6] + 1.01 * offsets).any()


@pytest.mark.parametrize("scale", ["linear", "log", "symlog"])
def test_circles_follow_the_scale_shift_and_factor_of_the_subplot(scale):
    canvas = Canvas()
    ax = canvas.add_subplot(xshift=3, xscale=2, yshift=-1, yscale=10)
    ax.set_xscale(scale)
    ax.set_yscale(scale)
    ax.add_patch(mpatches.Circle((5, 6), 2), hover="disk")

    fig = canvas.get_plotly_fig()
    (shape,) = fig.layout.shapes
    corners = _corners(shape)
    (area,) = [trace for trace in fig.data if trace.hovertext == "disk"]
    np.testing.assert_allclose(np.transpose([area.x, area.y])[:-1], corners)
    if scale == "symlog":
        corners = np.sign(corners) * (10 ** np.abs(corners) - 1)
    x, y = corners[:, 0] / 2 - 3, corners[:, 1] / 10 + 1
    np.testing.assert_allclose(np.hypot(x - 5, y - 6), 2)


def test_a_circle_without_a_radius_is_a_point():
    canvas, ax = Canvas.subplots()
    ax.add_patch(mpatches.Circle((5, 6), 0))

    (shape,) = canvas.get_plotly_fig().layout.shapes
    np.testing.assert_allclose(_corners(shape), np.broadcast_to([5, 6], (128, 2)))


def test_a_polygon_without_corners_draws_nothing():
    canvas, ax = Canvas.subplots()
    ax.add_patch(mpatches.Polygon(np.empty((0, 2))))

    assert not canvas.get_plotly_fig().layout.shapes


@pytest.mark.parametrize(
    "patch",
    [
        lambda **kw: mpatches.Arc((5, 6), 4, 1, theta2=90, **kw),
        lambda **kw: mpatches.Wedge((5, 6), 2, 0, 90, **kw),
        lambda **kw: mpatches.FancyBboxPatch((5, 6), 2, 1, **kw),
    ],
    ids=["Arc", "Wedge", "FancyBboxPatch"],
)
def test_patches_plotly_cannot_draw_are_refused(patch):
    canvas, ax = Canvas.subplots()
    ax.plot([0, 1], [0, 1])
    ax.add_patch(patch(label="patch"))
    ax.set_legend(True)

    with pytest.raises(NotImplementedError, match=type(patch()).__name__):
        canvas.get_plotly_fig()
    fig = canvas.plot_plotly(show=False, allow_unsupported=True)
    assert len(fig.data) == 1 and not fig.layout.shapes


def test_no_shape_has_a_path_command_plotly_does_not_know():
    for draw, _ in DRAWN.values():
        canvas, ax = Canvas.subplots()
        draw(ax)
        for shape in canvas.get_plotly_fig().layout.shapes:
            assert not set(re.findall("[A-Z]", shape.path or "")) - {*"MLHVQCTSZ"}
