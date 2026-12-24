"""Color-mapped plots take Matplotlib's colormaps and limits with Plotly."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from plotly.colors import sample_colorscale  # noqa: E402

from maxplotlib import Canvas  # noqa: E402

Z = np.arange(9.0).reshape(3, 3)
X = [0, 1, 2]
TRIANGLES = ([0, 1, 0, 1], [0, 0, 1, 1], [[0, 1, 2], [1, 3, 2]])


def _tripcolor(ax, values=(0.0, 8.0), **kwargs):
    x, y, triangles = TRIANGLES
    ax.tripcolor(x, y, values, triangles=triangles, **kwargs)


DRAW = {
    "pcolor": lambda ax, **kw: ax.pcolor(X, X, Z, **kw),
    "pcolorfast": lambda ax, **kw: ax.pcolorfast(X, X, Z[:2, :2], **kw),
    "hexbin": lambda ax, **kw: ax.hexbin([0, 1, 1], [0, 1, 1], gridsize=4, **kw),
    "matshow": lambda ax, **kw: ax.matshow(Z, **kw),
    "tripcolor": _tripcolor,
}


def _canvas(method, **kwargs):
    canvas, ax = Canvas.subplots()
    DRAW[method](ax, **kwargs)
    return canvas, ax


def _scale(fig):
    """The colorscale, limits and colorbar of the last trace."""
    trace = fig.data[-1]
    if trace.type == "scatter":
        marker = trace.marker
        return marker, marker.cmin, marker.cmax
    return trace, trace.zmin, trace.zmax


@pytest.mark.parametrize("method", DRAW)
@pytest.mark.parametrize(
    "cmap", [None, "coolwarm", "RdBu_r", plt.get_cmap("magma")], ids=str
)
def test_colors_at_both_ends_are_those_of_matplotlib(method, cmap):
    canvas, _ = _canvas(method, **({} if cmap is None else {"cmap": cmap}))

    scale, _, _ = _scale(canvas.get_plotly_fig())

    colormap = plt.get_cmap(cmap)
    ends = [scale.colorscale[0][1], scale.colorscale[-1][1]]
    assert ends == [to_hex(colormap(0.0)), to_hex(colormap(1.0))]


@pytest.mark.parametrize("method", DRAW)
def test_an_unknown_colormap_is_refused(method):
    canvas, _ = _canvas(method, cmap="no_such_map")
    with pytest.raises(ValueError, match="no_such_map"):
        canvas.get_plotly_fig()


@pytest.mark.parametrize("method", DRAW)
def test_limits_reach_the_trace(method):
    canvas, _ = _canvas(method, vmin=-1, vmax=20)

    assert _scale(canvas.get_plotly_fig())[1:] == (-1, 20)


@pytest.mark.parametrize("method", DRAW)
def test_a_single_limit_reaches_the_trace(method):
    canvas, _ = _canvas(method, vmax=20)

    assert _scale(canvas.get_plotly_fig())[2] == 20


@pytest.mark.parametrize("method", DRAW)
def test_the_colorbar_belongs_to_the_plot_before_it(method):
    canvas, ax = Canvas.subplots()
    ax.imshow(Z)
    DRAW[method](ax)
    ax.add_colorbar(label="density")

    fig = canvas.get_plotly_fig()
    scale, _, _ = _scale(fig)
    assert scale.showscale is True
    assert scale.colorbar.title.text == "density"
    assert fig.data[0].colorbar.title.text is None


@pytest.mark.parametrize("method", DRAW)
def test_the_colorbar_works_with_matplotlib_too(method):
    canvas, ax = _canvas(method, colorbar=True)
    ax.add_colorbar(label="density")

    fig, _ = canvas.render(backend="matplotlib")

    (bar,) = [a for a in fig.axes if a.get_label() == "<colorbar>"]
    assert bar.get_ylabel() == "density"
    # without a plot of its own, Matplotlib draws an empty bar from 0 to 1
    assert bar._colorbar.mappable.axes is fig.axes[0]


def _fills(**kwargs):
    canvas, _ = _canvas("tripcolor", **kwargs)
    fig = canvas.get_plotly_fig()
    return [t.fillcolor for t in fig.data if t.fill == "toself"], fig.data[-1].marker


def test_tripcolor_colors_each_triangle_by_its_limits():
    fills, marker = _fills(cmap="coolwarm", vmin=0, vmax=16)

    assert fills == sample_colorscale(list(map(list, marker.colorscale)), [0.0, 0.5])
    assert not marker.showscale


def test_tripcolor_leaves_out_nan_and_draws_constant_data():
    assert len(_fills(values=(np.nan, 1.0))[0]) == 1
    fills, _ = _fills(values=(2.0, 2.0))
    assert len(set(fills)) == 1 and len(fills) == 2


@pytest.mark.parametrize("method", ["pcolor", "matshow"])
def test_nan_cells_stay_empty(method):
    data = Z.copy()
    data[1, 1] = np.nan
    canvas, ax = Canvas.subplots()
    ax.matshow(data) if method == "matshow" else ax.pcolor(X, X, data)

    assert np.isnan(np.asarray(canvas.get_plotly_fig().data[0].z, dtype=float)[1, 1])
