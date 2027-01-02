"""The live page: what it serves, and what it keeps between two updates."""

import json
import urllib.error
import urllib.request

import matplotlib

matplotlib.use("Agg")

import plotly.graph_objects as go
import pytest
from matplotlib import pyplot as plt

from maxplotlib import Canvas
from maxplotlib.live import LivePage


@pytest.fixture
def page():
    with LivePage("Run <1>") as page:
        yield page


def get(page, path="", **headers):
    request = urllib.request.Request(page.url + path, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as reply:
        return reply.status, reply.read().decode()


def figures(page, after=0):
    status, text = get(page, f"figures?after={after}")
    return json.loads(text) if status == 200 else None


def line(y):
    return go.Figure(go.Scatter(y=y))


def test_the_page_and_its_script_come_from_this_process(page):
    status, text = get(page)
    assert status == 200 and "Run &lt;1&gt;" in text and "https://" not in text
    assert "Plotly" in get(page, "plotly.js")[1]


def test_matplotlib_figures_canvases_and_plotly_figures_are_shown(page):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    canvas, subplot = Canvas.subplots()
    subplot.plot([1, 2], [3, 4])
    page.show([fig, canvas, line([1, 2])], status="running")
    plt.close(fig)
    news = figures(page)
    assert news["status"] == "running"
    assert [f["name"] for f in news["figures"]] == ["Figure 1", "Figure 2", "Figure 3"]
    assert all(f["figure"]["data"] for f in news["figures"])


def test_only_a_changed_figure_gets_a_new_revision(page):
    assert figures(page) is None
    page.show({"a": line([1]), "b": line([1])})
    first = figures(page)
    page.show({"a": line([1]), "b": line([2])})
    second = figures(page, after=first["version"])
    old, new = ([f["revision"] for f in news["figures"]] for news in (first, second))
    assert new[0] == old[0] and new[1] != old[1]
    # what makes Plotly keep the zoom
    layouts = [f["figure"]["layout"] for f in second["figures"]]
    assert [layout["uirevision"] for layout in layouts] == ["a", "b"]
    assert figures(page, after=second["version"]) is None


def test_something_else_than_a_figure_leaves_the_page_as_it_is(page):
    page.show(line([1]))
    before = figures(page)
    with pytest.raises(TypeError, match="not int"):
        page.show([line([2]), 3])
    assert figures(page) == before


@pytest.mark.parametrize(
    ("path", "host", "code"),
    [("figures", "example.com", 403), ("../secret", "localhost", 404)],
)
def test_other_hosts_and_paths_are_refused(page, path, host, code):
    with pytest.raises(urllib.error.HTTPError) as error:
        get(page, path, Host=host)
    assert error.value.code == code


def test_open_shows_the_address(page, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    page.open()
    assert opened == [page.url]
