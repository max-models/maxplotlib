"""Saving chosen layers, and one file per layer."""

import os
import subprocess
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pytest

from maxplotlib import Canvas

BACKENDS = {"matplotlib": ".png", "plotext": ".txt", "plotly": ".html"}


def make_canvas(layers=(1, 0)) -> Canvas:
    canvas = Canvas()
    for i, layer in enumerate(layers):
        canvas.plot([0, 1], [0, i + 1], label=f"line {layer}", layer=layer)
    canvas.set_legend(True)
    return canvas


def saved_lines(monkeypatch) -> list[list[str]]:
    """Record the lines of each Matplotlib figure that is saved."""
    saved = []
    savefig = plt.Figure.savefig

    def record(fig, *args, **kwargs):
        saved.append([line.get_label() for line in fig.axes[0].get_lines()])
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", record)
    return saved


@pytest.mark.parametrize("backend, extension", BACKENDS.items())
def test_one_file_per_layer(backend, extension, tmp_path) -> None:
    name = tmp_path / f"a{extension}"
    make_canvas().savefig(name, backend=backend, layer_by_layer=True)
    first, second = tmp_path / f"a_[0]{extension}", tmp_path / f"a_[0, 1]{extension}"
    assert set(tmp_path.iterdir()) == {first, second}
    if backend != "matplotlib":
        assert "line 1" not in first.read_text()
        assert "line 0" in first.read_text()
        assert "line 1" in second.read_text() and "line 0" in second.read_text()


def test_matplotlib_draws_the_layers_up_to_each(tmp_path, monkeypatch) -> None:
    saved = saved_lines(monkeypatch)
    canvas = make_canvas([2, "b", 0, "a"])
    canvas.savefig(tmp_path / "a.png", layer_by_layer=True)
    lines = ["line 0", "line 2", "line b", "line a"]
    assert [set(labels) for labels in saved] == [set(lines[: n + 1]) for n in range(4)]
    saved.clear()
    canvas.savefig(tmp_path / "a.png", layers=["a", 2], layer_by_layer=True)
    assert [set(labels) for labels in saved] == [{"line 2"}, {"line 2", "line a"}]


@pytest.mark.parametrize("backend, extension", BACKENDS.items())
def test_name_of_chosen_layers(backend, extension, tmp_path) -> None:
    make_canvas().savefig(tmp_path / f"b{extension}", backend=backend, layers=[0])
    assert [path.name for path in tmp_path.iterdir()] == [f"b_[0]{extension}"]


@pytest.mark.parametrize("as_type", [str, lambda path: path], ids=["str", "Path"])
def test_name_without_extension(as_type, tmp_path) -> None:
    make_canvas().savefig(as_type(tmp_path / "b"), layers=[0])
    assert [path.name for path in tmp_path.iterdir()] == ["b_[0].png"]


def test_chosen_layers_of_a_rendered_canvas(tmp_path, monkeypatch) -> None:
    canvas = make_canvas()
    fig, ax = canvas.render()
    fig.axes[0].axhline(0.5, label="added")
    figures = plt.get_fignums()
    saved = saved_lines(monkeypatch)
    canvas.savefig(tmp_path / "a.png", layers=[0])
    canvas.savefig(tmp_path / "a.png", layer_by_layer=True)
    canvas.savefig(tmp_path / "a.png")
    assert saved[:2] == [["line 0"], ["line 0"]]
    assert set(saved[2]) == {"line 0", "line 1"}
    assert set(saved[3]) == {"line 0", "line 1", "added"}
    assert canvas.get_axes() == fig.axes
    assert plt.get_fignums() == figures


def test_all_layers_after_chosen_ones(tmp_path, monkeypatch) -> None:
    canvas = make_canvas()
    saved = saved_lines(monkeypatch)
    canvas.savefig(tmp_path / "a.png", layers=[0])
    canvas.savefig(tmp_path / "a.png")
    assert saved[0] == ["line 0"] and set(saved[1]) == {"line 0", "line 1"}


@pytest.mark.parametrize("backend, extension", BACKENDS.items())
@pytest.mark.parametrize("layers", [[], [7]], ids=str)
def test_no_layer_gives_an_empty_plot(layers, backend, extension, tmp_path) -> None:
    make_canvas().savefig(tmp_path / f"a{extension}", backend=backend, layers=layers)
    path = tmp_path / f"a_{layers}{extension}"
    if backend == "matplotlib":
        make_canvas().savefig(tmp_path / "all.png")
        everything = mpimg.imread(tmp_path / "all.png")
        assert np.sum(mpimg.imread(path) < 1) < np.sum(everything < 1)
    else:
        assert "line 0" not in path.read_text()


def test_canvas_with_a_diagram(tmp_path) -> None:
    canvas = Canvas(ncols=2)
    canvas.add_subplot(col=0).plot([0, 1], [0, 1], layer=1)
    diagram = canvas.add_tikzfigure(col=1)
    diagram.add_node(0, 0, content="A", layer=0)
    diagram.add_node(1, 0, content="B", layer="notes")
    canvas.savefig(tmp_path / "a.png", layer_by_layer=True)
    names = {"a_[0].png", "a_[0, 1].png", "a_[0, 1, 'notes'].png"}
    assert {path.name for path in tmp_path.iterdir()} == names


def test_layers_with_the_tikz_backend(tmp_path) -> None:
    canvas = make_canvas()
    canvas.savefig(tmp_path / "a.tikz", backend="tikzfigure", layer_by_layer=True)
    first, second = tmp_path / "a_[0].tikz", tmp_path / "a_[0, 1].tikz"
    assert set(tmp_path.iterdir()) == {first, second}
    assert first.read_text().count(r"\addplot") < second.read_text().count(r"\addplot")


def test_order_of_the_layers() -> None:
    names = ["z", 10, "a", 9, -1, "m", 0.5]
    assert make_canvas(names).layers == [-1, 0.5, 9, 10, "z", "a", "m"]
    code = (
        "from maxplotlib import Canvas; c = Canvas()\n"
        "for name in 'qwertyuiop': c.plot([0, 1], [0, 1], layer=name)\n"
        "print(''.join(c.layers))"
    )
    runs = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            stdout=subprocess.PIPE,
            text=True,
        )
        for seed in "12"
    ]
    assert [run.communicate()[0].strip() for run in runs] == ["qwertyuiop"] * 2


def test_messages(tmp_path, capsys) -> None:
    canvas = make_canvas()
    canvas.savefig(tmp_path / "a.png", layer_by_layer=True)
    assert capsys.readouterr().out == ""
    canvas.savefig(tmp_path / "a.png", layers=[0], verbose=True)
    assert capsys.readouterr().out == f"Saved {tmp_path / 'a_[0].png'}\n"
