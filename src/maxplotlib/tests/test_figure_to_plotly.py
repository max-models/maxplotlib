"""The conversion of drawn Matplotlib figures and animations to Plotly."""

import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch

from maxplotlib.backends.plotly import (
    PlotlyConversionWarning,
    animation_to_plotly,
    bare,
    figure_to_plotly,
    get_math,
    mathjax_source,
    plotly_text,
    set_math,
)
from maxplotlib.backends.plotly.convert import PX_PER_PT


@pytest.fixture(autouse=True)
def strict_and_clean():
    """Every conversion here is complete, and leaves no figures behind."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", PlotlyConversionWarning)
        yield
    plt.close("all")


def grid(n=30):
    x = np.linspace(0.0, 1.0, n)
    return np.meshgrid(x, x)


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"fit: $\gamma$ = 0.1", "fit: γ = 0.1"),
        ("$p_0$", "p<sub>0</sub>"),
        (r"$v_\parallel$", "v<sub>∥</sub>"),
        (r"$\Delta$ wave", "Δ wave"),
        (r"$E_{x}^{2}$", "E<sub>x</sub><sup>2</sup>"),
        ("a < b", "a &lt; b"),
        ("costs $5", "costs $5"),
        (None, ""),
    ],
)
def test_mathtext_becomes_plotly_text(text, expected):
    assert plotly_text(text) == expected


def test_bars_become_bar_traces():
    """ax.bar and ax.barh become bar traces (not rectangle shapes), histograms too."""
    fig, (left, right) = plt.subplots(1, 2)
    rho = np.array([0.25, 0.5, 0.75])
    left.bar(rho, [1.0, 2.0, 3.0], width=0.25, edgecolor="k", label="volume")
    left.legend()
    right.barh([0, 1], [2.0, 4.0], left=[1.0, 1.0], color="C1")
    right.hist([0.1, 0.2, 0.2, 0.7], bins=[0.0, 0.5, 1.0])
    figure = figure_to_plotly(fig)
    bars = [trace for trace in figure.data if trace.type == "bar"]
    assert len(bars) == 3 and not figure.layout.shapes
    vertical, horizontal, histogram = bars
    assert vertical.orientation == "v"
    assert np.allclose(vertical.x, rho) and np.allclose(vertical.y, [1.0, 2.0, 3.0])
    assert np.allclose(vertical.width, 0.25) and vertical.marker.line.width > 0
    assert vertical.name == "volume" and vertical.showlegend
    assert horizontal.orientation == "h"
    assert np.allclose(horizontal.x, [2.0, 4.0]) and np.allclose(horizontal.y, [0, 1])
    assert np.allclose(horizontal.base, [1.0, 1.0])
    assert np.allclose(histogram.y, [3, 1]) and np.allclose(histogram.x, [0.25, 0.75])
    assert figure.layout.bargap == 0 and figure.layout.barmode == "overlay"


@pytest.mark.parametrize("which", ["x", "y"])
def test_tick_labels_are_kept(which):
    """set_xticks and set_yticks with labels name the ticks, formulas and markup included."""
    fig, ax = plt.subplots()
    ax.plot([0, 2], [0, 2])
    getattr(ax, f"set_{which}ticks")(range(3), ["a", r"$\omega_0$", "b<c"])
    layout = figure_to_plotly(fig).layout
    named, plain = layout.xaxis, layout.yaxis
    if which == "y":
        named, plain = plain, named
    assert named.tickvals == (0, 1, 2)
    assert named.ticktext == ("a", "ω<sub>0</sub>", "b&lt;c")
    assert plain.tickvals is None and plain.ticktext is None


@pytest.mark.parametrize("which", ["x", "y"])
def test_categorical_bars_keep_their_names(which):
    fig, ax = plt.subplots()
    (ax.bar if which == "x" else ax.barh)(["a", "b"], [1, 2])
    layout = figure_to_plotly(fig).layout
    named, plain = layout.xaxis, layout.yaxis
    if which == "y":
        named, plain = plain, named
    assert named.tickvals == (0, 1) and named.ticktext == ("a", "b")
    assert plain.tickvals is None and plain.ticktext is None


def test_labels_of_a_fixed_formatter_follow_the_tick_positions():
    from matplotlib.ticker import FixedFormatter, FixedLocator

    fig, ax = plt.subplots()
    ax.plot([0, 2], [0, 2])
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1.5]))
    ax.xaxis.set_major_formatter(FixedFormatter(["low", "high"]))
    axis = figure_to_plotly(fig).layout.xaxis
    assert axis.tickvals == (0.5, 1.5) and axis.ticktext == ("low", "high")


def test_a_twin_axis_keeps_its_tick_labels():
    """A twin has its own ticks: automatic ones, unless they are named."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    twin = ax.twinx()
    twin.plot([0, 1], [0, 2])
    assert figure_to_plotly(fig).layout.yaxis2.tickmode == "auto"
    twin.set_yticks([0, 2], ["off", "on"])
    axis = figure_to_plotly(fig).layout.yaxis2
    assert axis.tickmode == "array"
    assert axis.tickvals == (0, 2) and axis.ticktext == ("off", "on")


def test_numeric_and_log_ticks_have_no_tick_text():
    from matplotlib.ticker import FuncFormatter

    fig, (left, right) = plt.subplots(1, 2)
    left.plot([0, 2], [0, 2])
    left.set_xticks([0, 1, 2])
    left.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    right.loglog([1, 1000], [1, 1000])
    layout = figure_to_plotly(fig).layout
    assert layout.xaxis.tickvals == (0, 1, 2)
    for axis in (layout.yaxis, layout.xaxis2, layout.yaxis2):
        assert axis.tickvals is None
    assert layout.xaxis2.type == "log" and layout.xaxis2.dtick == 1
    for axis in (layout.xaxis, layout.yaxis, layout.xaxis2, layout.yaxis2):
        assert axis.ticktext is None and axis.tickmode is None


def test_an_unfilled_polygon_keeps_its_outline():
    """A step histogram is an unfilled polygon: its outline is the line, not a transparent fill."""
    fig, ax = plt.subplots()
    ax.hist([0.1, 0.2, 0.7, 0.8, 0.9], bins=[0.0, 0.5, 1.0], histtype="step", label="h")
    ax.fill([0, 1, 1], [0, 0, 1], color="C1", alpha=0.25, label="area")
    ax.legend()
    figure = figure_to_plotly(fig)
    area, outline = sorted(figure.data, key=lambda trace: trace.name)
    assert outline.fill == "none" and outline.line.width > 0
    assert outline.line.color == "rgba(31, 119, 180, 1)" and outline.name == "h"
    assert area.fill == "toself" and area.line.width == 0


def test_panels_with_titles_get_a_top_margin():
    """The titles of the top row of panels need room in pixels, whatever the figure's height."""
    fig, axes = plt.subplots(1, 2)
    for ax in axes:
        ax.plot([0, 1], [0, 1])
    assert figure_to_plotly(fig).layout.margin.t == 8
    axes[0].set_title("left panel")
    assert figure_to_plotly(fig).layout.margin.t == 30


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"$\sigma_s$ [m$^2$]", r"$\sigma_s\text{ [m}^2\text{]}$"),
        (r"fit: $\gamma$ = 0.1", r"$\text{fit: }\gamma\text{ = 0.1}$"),
        (r"$\rho = \sqrt{\psi_n}$", r"$\rho = \sqrt{\psi_n}$"),
        (r"$\mathdefault{10^{2}}$", r"${10^{2}}$"),
        (r"a {b} & 5% <c>", "a {b} &amp; 5% &lt;c&gt;"),  # no formula: as before
        (
            r"50% of $x$ & {y}",
            r"$\text{50}\%\text{ of }x\text{ }\&\text{ }\{\text{y}\}$",
        ),
        ("two\nlines $x$", "two<br>lines x"),  # a formula is one line
    ],
)
def test_latex_labels_are_one_formula(text, expected):
    assert plotly_text(text, math="latex") == expected


def test_set_math_writes_the_labels_as_latex():
    previous = set_math("latex")
    try:
        assert previous == "unicode" and get_math() == "latex"
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label=r"$n_e$ profile")
        ax.plot([0, 1], [1, 0], label="plain")
        ax.set_xlabel(r"$\rho$")
        ax.set_title(r"$\sigma_s$ [m$^2$]")
        ax.legend()
        figure = figure_to_plotly(fig)
    finally:
        set_math(previous)
    latex, plain = figure.data
    assert figure.layout.xaxis.title.text == r"$\rho$"
    assert figure.layout.title.text == r"$\sigma_s\text{ [m}^2\text{]}$"
    assert latex.name == r"$n_e\text{ profile}$"
    # plotly.js does not typeset hover labels: the Unicode form there
    assert latex.hovertemplate == "(%{x}, %{y})<extra>n<sub>e</sub> profile</extra>"
    assert plain.name == "plain" and plain.hovertemplate is None
    with pytest.raises(ValueError, match="unknown math mode"):
        set_math("mathml")


@pytest.mark.parametrize("origin", ["upper", "lower"])
def test_an_image_is_a_heatmap_over_its_extent(origin):
    values = np.arange(12.0).reshape(3, 4)
    fig, ax = plt.subplots()
    image = ax.imshow(
        values, origin=origin, extent=(0, 4, 0, 3), cmap="magma", alpha=0.5
    )
    fig.colorbar(image, label="value")
    converted = figure_to_plotly(fig, strict=True)
    trace = converted.data[0]
    assert trace.type == "heatmap"
    np.testing.assert_allclose(trace.x, [0, 1, 2, 3, 4])
    np.testing.assert_allclose(trace.y, [0, 1, 2, 3])
    # the bottom row of the heatmap is the row drawn at the bottom of the extent
    bottom = values[-1] if origin == "upper" else values[0]
    np.testing.assert_allclose(np.asarray(trace.z)[0], bottom)
    assert trace.opacity == 0.5
    assert converted.layout.coloraxis.colorbar.title.text == "value"


def test_an_image_on_an_inverted_axis_and_a_log_scale():
    from matplotlib.colors import LogNorm

    values = np.array([[1.0, 10.0], [100.0, 1000.0]])
    fig, ax = plt.subplots()
    ax.imshow(values, norm=LogNorm())  # the default extent: y points down
    trace = figure_to_plotly(fig, strict=True).data[0]
    np.testing.assert_allclose(trace.y, [-0.5, 0.5, 1.5])
    np.testing.assert_allclose(np.asarray(trace.z), np.log10(values))
    np.testing.assert_allclose(np.asarray(trace.customdata), values)


def test_an_rgb_image_is_reported():
    fig, ax = plt.subplots()
    ax.imshow(np.zeros((2, 2, 3)))
    with pytest.warns(PlotlyConversionWarning, match="RGB"):
        figure_to_plotly(fig)


def test_a_log_color_scale_is_drawn_in_decades():
    X, Y = grid()
    fig, ax = plt.subplots()
    values = np.exp(6 * X) * (1 + Y)
    mesh = ax.pcolormesh(X, Y, values[:-1, :-1], norm=LogNorm())
    fig.colorbar(mesh, ax=ax, label="n")
    converted = figure_to_plotly(fig)
    heatmap = next(t for t in converted.data if t.type == "heatmap")
    np.testing.assert_allclose(
        np.nanmax(heatmap.z), np.log10(values[:-1, :-1].max()), rtol=1e-6
    )
    np.testing.assert_allclose(np.nanmax(heatmap.customdata), values[:-1, :-1].max())
    axis = converted.layout.coloraxis
    assert axis.cmin == pytest.approx(np.log10(values[:-1, :-1].min()))
    assert "10<sup>1</sup>" in axis.colorbar.ticktext
    assert "customdata" in heatmap.hovertemplate


def test_a_narrow_log_scale_still_gets_ticks():
    X, Y = grid()
    fig, ax = plt.subplots()
    mesh = ax.pcolormesh(X, Y, (2 + X)[:-1, :-1], norm=LogNorm())
    fig.colorbar(mesh, ax=ax)
    bar = figure_to_plotly(fig).layout.coloraxis.colorbar
    assert len(bar.tickvals) == 3 and len(bar.ticktext) == 3


def test_a_log_scale_on_a_curvilinear_mesh_and_a_scatter():
    X, Y = grid(12)
    fig, (a, b) = plt.subplots(1, 2)
    a.pcolormesh(X + 0.3 * Y, Y, (1 + X)[:-1, :-1] * 10, norm=LogNorm())
    points = b.scatter([0, 1, 2], [0, 1, 2], c=[1, 10, 100], norm=LogNorm())
    fig.colorbar(points, ax=b)
    converted = figure_to_plotly(fig)
    markers = [
        t for t in converted.data if t.type == "scatter" and t.marker.color is not None
    ]
    colors = np.concatenate([np.atleast_1d(t.marker.color) for t in markers])
    assert np.nanmax(colors) <= 2.0 + 1e-6  # log10(100)


def test_filled_contours_become_filled_bands():
    X, Y = grid()
    fig, ax = plt.subplots()
    bands = ax.contourf(X, Y, np.sin(6 * X) * np.cos(4 * Y), levels=5)
    fig.colorbar(bands, ax=ax)
    converted = figure_to_plotly(fig)
    fills = [t for t in converted.data if getattr(t, "fill", None) == "toself"]
    assert len(fills) >= 4
    assert all(" to " in t.name for t in fills)
    assert converted.layout.coloraxis.showscale


def test_a_line_in_axes_coordinates_is_a_path_in_the_domain():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.plot([0.1, 0.5, 0.9], [0.1, 0.8, 0.1], transform=ax.transAxes, color="red")
    shapes = figure_to_plotly(fig).layout.shapes
    (path,) = [s for s in shapes if s.type == "path"]
    assert path.xref == "x domain" and path.yref == "y domain"
    assert path.path.startswith("M 0.1,0.1 L 0.5,0.8")


@pytest.mark.parametrize(
    ("style", "side"), [("<->", "end+start"), ("->", "end"), ("<-", "start")]
)
def test_arrows_become_annotation_arrows(style, side):
    fig, ax = plt.subplots()
    ax.add_patch(FancyArrowPatch((0.1, 0.2), (0.8, 0.2), arrowstyle=style, color="red"))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    (note,) = figure_to_plotly(fig).layout.annotations
    assert (note.ax, note.ay, note.x, note.y) == (0.1, 0.2, 0.8, 0.2)
    assert note.axref == "x" and note.ayref == "y" and note.showarrow
    assert note.arrowside == side and note.arrowcolor.startswith("rgba(255, 0, 0")


def test_a_plain_arrow_is_a_line():
    fig, ax = plt.subplots()
    ax.add_patch(FancyArrowPatch((0.0, 0.0), (1.0, 1.0), arrowstyle="-"))
    converted = figure_to_plotly(fig)
    assert not converted.layout.annotations
    (line,) = converted.layout.shapes
    assert line.type == "line" and (line.x1, line.y1) == (1.0, 1.0)


def test_rotated_text_keeps_its_angle_and_axes_off_are_hidden():
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "4 mm", rotation=90)
    ax.text(0.2, 0.2, "flat")
    ax.set_axis_off()
    converted = figure_to_plotly(fig)
    angles = {a.text: a.textangle for a in converted.layout.annotations}
    assert angles["4 mm"] == -90 and angles["flat"] is None
    assert (
        converted.layout.xaxis.visible is False
        and converted.layout.yaxis.visible is False
    )


def test_pooled_colored_lines_stay_below_later_artists():
    fig, ax = plt.subplots()
    colored = LineCollection([np.array([[0, 0], [1, 1]]), np.array([[0, 1], [1, 0]])])
    colored.set_array(np.array([0.0, 1.0]))
    ax.add_collection(colored)
    plain = LineCollection(
        [np.array([[0, 0.5], [1, 0.5]])], colors="C1", linewidths=3, zorder=5
    )
    ax.add_collection(plain)
    data = list(figure_to_plotly(fig).data)
    orange = [
        k
        for k, t in enumerate(data)
        if (t.line.color or "").startswith("rgba(255, 127, 14")
    ]
    pooled = [
        k for k, t in enumerate(data) if t.showlegend is False and t.mode == "lines"
    ]
    pooled = [k for k in pooled if k not in orange]
    # the uniform collection keeps its width, and is drawn after (above) the pooled colors
    assert len(orange) == 1 and data[orange[0]].line.width == pytest.approx(
        3 * PX_PER_PT
    )
    assert pooled and orange[0] > max(pooled)


def test_only_a_figure_with_a_formula_loads_mathjax():
    fig, ax = plt.subplots()
    ax.set_title("$x$")
    assert mathjax_source(figure_to_plotly(fig)) is False
    previous = set_math("latex")
    try:
        assert mathjax_source(figure_to_plotly(fig)) == "cdn"
    finally:
        set_math(previous)


def moving_field():
    """A heatmap that changes over a contour that does not."""
    X, Y = grid(8)
    fig, ax = plt.subplots()
    mesh = ax.pcolormesh(X, Y, X[:-1, :-1], vmin=0, vmax=3)
    ax.contour(X, Y, Y, levels=[0.5])

    def update(i):
        mesh.set_array((i + 1) * X[:-1, :-1])
        ax.set_title(f"step {i}")

    return FuncAnimation(fig, update, frames=3, cache_frame_data=False)


def test_an_animation_gets_a_slider_over_its_frames():
    figure = animation_to_plotly(moving_field())
    assert [frame.layout.title.text for frame in figure.frames] == [
        "step 0",
        "step 1",
        "step 2",
    ]
    (slider,) = figure.layout.sliders
    assert [step.label for step in slider.steps] == ["0", "1", "2"]
    assert len(figure.layout.updatemenus) == 1  # Play and Pause
    # the contour is stored once, in the figure
    assert all(len(frame.data) < len(figure.data) for frame in figure.frames)


def test_the_hints_of_an_animation_name_its_slider_and_keep_its_fields():
    animation = moving_field()
    animation._plotly_sweep = ("$t$", [0.0, 0.5, 1.0])
    animation._plotly_still = True
    figure = animation_to_plotly(animation, play=False)
    (slider,) = figure.layout.sliders
    assert slider.currentvalue.prefix == "t = "
    assert [step.label for step in slider.steps] == ["0", "0.5", "1"]
    assert not figure.layout.updatemenus
    assert all(not frame.data for frame in figure.frames)


def test_an_animation_needs_a_label_for_every_frame():
    with pytest.raises(ValueError, match="2 labels for 3 frames"):
        animation_to_plotly(moving_field(), labels=["a", "b"])


def test_a_bare_figure_has_its_data_only():
    X, Y = grid(8)
    fig, ax = plt.subplots()
    ax.set_title("field")
    fig.colorbar(ax.pcolormesh(X, Y, X[:-1, :-1]))
    figure = bare(figure_to_plotly(fig))
    assert figure.data and figure.layout.title.text is None
    assert figure.layout.xaxis.visible is False
    assert figure.layout.coloraxis.showscale is False
