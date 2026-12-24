"""The fonts of texts in Plotly are those of Matplotlib."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from matplotlib.font_manager import FontProperties, weight_dict  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

DRAW = {
    "text": lambda ax, **kw: ax.text(0, 0, "t", **kw),
    "annotate": lambda ax, **kw: ax.annotate("t", (0, 0), **kw),
}
NAMED_SIZES = (
    "xx-small x-small small medium large x-large xx-large larger smaller".split()
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _fonts(method, canvas_size=10, **kwargs):
    """Plotly's font, and the text Matplotlib draws on the same canvas."""
    canvas, ax = Canvas.subplots(fontsize=canvas_size)
    DRAW[method](ax, **kwargs)
    (note,) = canvas.get_plotly_fig().layout.annotations
    canvas.render(backend="matplotlib")
    (text,) = canvas._matplotlib_axes[0, 0].texts
    return note.font, text


@pytest.mark.parametrize("method", DRAW)
@pytest.mark.parametrize("name", ["size", "fontsize"])
@pytest.mark.parametrize("fontsize", [10, 14])
@pytest.mark.parametrize("size", [20, 7.5, "20", *NAMED_SIZES])
def test_the_size_is_that_of_matplotlib(method, name, fontsize, size):
    font, text = _fonts(method, fontsize, **{name: size})
    assert font.size == pytest.approx(text.get_fontsize())


@pytest.mark.parametrize("method", DRAW)
@pytest.mark.parametrize("name", ["weight", "fontweight"])
@pytest.mark.parametrize("weight", ["bold", "normal", "light", "semibold", 300, 900])
def test_the_weight_is_that_of_matplotlib(method, name, weight):
    font, text = _fonts(method, **{name: weight})

    def number(weight):
        return weight_dict.get(weight, weight)

    assert number(font.weight) == number(text.get_fontweight())


@pytest.mark.parametrize("method", DRAW)
@pytest.mark.parametrize("name", ["family", "fontfamily", "fontname"])
@pytest.mark.parametrize("family", ["monospace", ["DejaVu Sans", "serif"]])
def test_the_family_is_that_of_matplotlib(method, name, family):
    font, text = _fonts(method, **{name: family})
    assert font.family.split(", ") == text.get_fontfamily()


@pytest.mark.parametrize("method", DRAW)
@pytest.mark.parametrize("name", ["style", "fontstyle"])
@pytest.mark.parametrize("style", ["normal", "italic", "oblique"])
def test_the_style_is_that_of_matplotlib(method, name, style):
    font, text = _fonts(method, **{name: style})
    drawn = text.get_fontstyle()
    assert font.style == ("italic" if drawn == "oblique" else drawn)


@pytest.mark.parametrize("name", ["fontproperties", "font"])
def test_font_properties_set_every_part(name):
    props = FontProperties(size=18, weight="bold", family="monospace", style="italic")
    font, _ = _fonts("text", **{name: props})
    assert font.to_plotly_json() == dict(
        size=18, weight="bold", family="monospace", style="italic"
    )
    font, text = _fonts("text", fontsize=9, **{name: props})
    assert font.size == text.get_fontsize() == 9


@pytest.mark.parametrize("method", DRAW)
def test_a_text_without_a_font_takes_that_of_the_figure(method):
    font, _ = _fonts(method, color="red", size=None)
    assert font.to_plotly_json() == {"color": "red"}


def test_unknown_values_are_refused_as_by_matplotlib():
    with pytest.raises(ValueError, match="[Ss]ize"):
        _fonts("text", size="huge")
    with pytest.raises(ValueError, match="weight"):
        _fonts("text", weight="fat")


def test_the_global_style_stays():
    before = plt.rcParams["font.size"]
    canvas, ax = Canvas.subplots(fontsize=before + 5)
    ax.text(0, 0, "t", size="large")
    canvas.get_plotly_fig()
    assert plt.rcParams["font.size"] == before


@pytest.mark.parametrize(("size", "points"), [({}, 20), ({"size": "large"}, 24)])
def test_the_head_of_an_arrow_follows_the_canvas(size, points):
    canvas, ax = Canvas.subplots(fontsize=20)
    ax.annotate("t", (0, 0), (1, 1), arrowprops={"arrowstyle": "->"}, **size)
    (note,) = canvas.get_plotly_fig().layout.annotations
    canvas.render(backend="matplotlib")
    (text,) = canvas._matplotlib_axes[0, 0].texts
    canvas._matplotlib_axes[0, 0].figure.canvas.draw()

    assert text.arrow_patch.get_mutation_scale() == pytest.approx(points)
    # Plotly's heads are 5 line widths wide
    assert 5 * note.arrowsize == pytest.approx(0.4 * points + 1)


def test_a_text_on_a_twin_takes_the_size_of_the_canvas():
    canvas, ax = Canvas.subplots(fontsize=20)
    ax.plot([0, 1], [0, 1])
    canvas.twinx().text(0, 0, "t", size="large")
    (note,) = canvas.get_plotly_fig().layout.annotations
    assert note.font.size == pytest.approx(24)


def test_named_sizes_of_the_legend_and_of_contour_labels():
    canvas, ax = Canvas.subplots(fontsize=20)
    ax.plot([0, 1], [0, 1], label="a")
    ax.contour([0, 1], [0, 1], [[0, 1], [1, 2]])
    ax.clabel(fontsize="small")
    ax.set_legend(True, fontsize="large")

    fig = canvas.get_plotly_fig()
    assert fig.layout.legend.font.size == pytest.approx(24)
    assert fig.data[-1].contours.labelfont.size == pytest.approx(16.66)
