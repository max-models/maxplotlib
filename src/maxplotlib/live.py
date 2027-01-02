"""Figures in a page of the browser that updates in place.

For a run that still goes, or a loop that improves a figure: draw again, call
:meth:`LivePage.show`, and the open page replaces the data. The zoom and the hidden legend entries
stay.

>>> page = LivePage("Density")
>>> page.open()
>>> while running():
...     page.show({"density": draw()}, status="running")

Figures are Matplotlib figures, canvases or Plotly figures. The page is served by this process, to
this machine only, and needs no internet. To watch a script on another machine, give the page a
fixed port there and forward it: ``ssh -L 8765:127.0.0.1:8765 <machine>``.
"""

from __future__ import annotations

import html
import json
import threading
import webbrowser
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

__all__ = ["LivePage"]

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
body { margin: 0; padding: 16px; font: 15px/1.5 system-ui, sans-serif; color: #1f2328; background: #f6f8fa; }
header { display: flex; flex-wrap: wrap; gap: 4px 16px; align-items: baseline; margin-bottom: 12px; }
h1 { font-size: 20px; margin: 0; }
#status { color: #59636e; }
#status.lost { color: #b42318; }
main { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
section { background: #fff; border: 1px solid #d1d9e0; border-radius: 6px; padding: 12px; max-width: 100%; box-sizing: border-box; }
h2 { font-size: 15px; margin: 0 0 8px; }
</style>
<script src="plotly.js"></script>
</head>
<body>
<header><h1>@TITLE@</h1><span id="status" role="status">waiting for the first figure</span></header>
<main></main>
<script>
const main = document.querySelector("main"), line = document.getElementById("status");
const shown = new Map();  // name -> {section, plot, figure, revision}
let version = 0;

// a figure keeps its shape, and is no wider than the window
function size(layout) {
  const width = layout.width || 700, height = layout.height || 450;
  const scale = Math.min(1, (main.clientWidth - 26) / width);
  return { width: width * scale, height: Math.max(height * scale, 240) };
}

function draw(entry) {
  const { data, layout, frames } = entry.figure;
  return Plotly.react(entry.plot, {
    data, frames, layout: { ...layout, ...size(layout) }, config: { displaylogo: false },
  });
}

async function update() {
  try {
    const reply = await fetch("figures?after=" + version, { cache: "no-store" });
    if (reply.status === 200) {
      const news = await reply.json();
      const names = new Set(news.figures.map((f) => f.name));
      for (const [name, entry] of shown) {
        if (!names.has(name)) { Plotly.purge(entry.plot); entry.section.remove(); shown.delete(name); }
      }
      for (const { name, revision, figure } of news.figures) {
        let entry = shown.get(name);
        if (!entry) {
          const section = document.createElement("section"), title = document.createElement("h2");
          const plot = document.createElement("div");
          title.textContent = name;
          section.append(title, plot);
          entry = { section, plot };
          shown.set(name, entry);
        }
        if (main.children[news.figures.findIndex((f) => f.name === name)] !== entry.section) main.append(entry.section);
        if (entry.revision !== revision) { entry.figure = figure; await draw(entry); entry.revision = revision; }
      }
      version = news.version;
      line.dataset.text = (news.status ? news.status + ", " : "") + "updated " + new Date().toLocaleTimeString();
    }
    line.textContent = line.dataset.text || "waiting for the first figure";
    line.className = "";
  } catch (error) {
    line.textContent = "no connection" + (line.dataset.text ? ", last " + line.dataset.text : "");
    line.className = "lost";
  }
  setTimeout(update, 1000);
}

let resizing;
addEventListener("resize", () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => shown.forEach((e) => Plotly.relayout(e.plot, size(e.figure.layout))), 150);
});
update();
</script>
</body>
</html>
"""


def _plotly_json(figure: Any) -> str:
    """A Matplotlib figure, a canvas or a Plotly figure as Plotly's JSON."""
    from matplotlib.figure import Figure

    from maxplotlib import Canvas
    from maxplotlib.backends.plotly import figure_to_plotly

    if isinstance(figure, Canvas):
        figure = figure.get_plotly_fig()
    elif isinstance(figure, Figure):
        figure = figure_to_plotly(figure)
    if not hasattr(figure, "to_plotly_json"):
        raise TypeError(
            "a live page shows Matplotlib figures, canvases and Plotly figures, "
            f"not {type(figure).__name__}"
        )
    return figure.to_json()


class LivePage:
    """A page in the browser whose figures are replaced in place.

    Parameters
    ----------
    title : str, optional
        The heading of the page.
    port : int, optional
        The port on this machine. Default: a free one.

    Examples
    --------
    >>> with LivePage("Residual") as page:
    ...     page.open()
    ...     for step in range(100):
    ...         page.show(draw(step), status=f"step {step}")
    """

    def __init__(self, title: str = "Figures", port: int = 0) -> None:
        self._page = _PAGE.replace("@TITLE@", html.escape(title)).encode()
        self._lock = threading.Lock()
        self._figures: dict[str, tuple[int, str]] = {}  # name -> revision, JSON
        self._status = ""
        self._version = 0
        self._server = ThreadingHTTPServer(("127.0.0.1", port), _handler(self))
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        """The address of the page."""
        return f"http://127.0.0.1:{self._server.server_address[1]}/"

    def show(self, figures: Any, *, status: str = "") -> None:
        """Replace the figures of the page.

        Parameters
        ----------
        figures : figure, sequence of figures or mapping of name to figure
            All figures of the page. A figure keeps its place and zoom by its name; without names
            they are called "Figure 1", "Figure 2", ...
        status : str, optional
            A line beside the title, e.g. how far the run is.

        Raises
        ------
        TypeError
            If one of them is not a figure. The page then stays as it is.
        """
        if not isinstance(figures, Mapping):
            if not isinstance(figures, (list, tuple)):
                figures = [figures]
            figures = {f"Figure {i}": figure for i, figure in enumerate(figures, 1)}
        new = {str(name): _plotly_json(figure) for name, figure in figures.items()}
        with self._lock:
            self._version += 1
            old = self._figures
            self._figures = {
                name: old[name]
                if name in old and old[name][1] == text
                else (self._version, text)
                for name, text in new.items()
            }
            self._status = status

    def open(self) -> None:
        """Open the page in the browser."""
        webbrowser.open(self.url)

    def close(self) -> None:
        """Stop serving the page. An open one keeps its last figures."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def _news(self, after: int) -> bytes | None:
        """The figures as JSON, or nothing if the page has version ``after``."""
        with self._lock:
            if after == self._version:
                return None
            figures, status, version = self._figures, self._status, self._version
        entries = []
        for name, (revision, text) in figures.items():
            figure = json.loads(text)
            # what Plotly keeps of the reader's changes as long as this stays the same
            figure.setdefault("layout", {}).setdefault("uirevision", name)
            entries.append({"name": name, "revision": revision, "figure": figure})
        news = {"version": version, "status": status, "figures": entries}
        return json.dumps(news).encode()

    def __enter__(self) -> LivePage:
        return self

    def __exit__(self, *error: object) -> None:
        self.close()


def _handler(page: LivePage) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
            # a website that points its own name at this machine must not read the figures
            host = urlsplit("//" + self.headers.get("Host", "")).hostname
            if host not in ("127.0.0.1", "localhost"):
                return self._reply(HTTPStatus.FORBIDDEN)
            url = urlsplit(self.path)
            if url.path == "/":
                return self._reply(HTTPStatus.OK, page._page, "text/html")
            if url.path == "/plotly.js":
                from plotly.offline import get_plotlyjs

                script = get_plotlyjs().encode()
                return self._reply(HTTPStatus.OK, script, "text/javascript")
            if url.path == "/figures":
                after = parse_qs(url.query).get("after", [""])[0]
                news = page._news(int(after) if after.isdecimal() else -1)
                if news is None:
                    return self._reply(HTTPStatus.NO_CONTENT)
                return self._reply(HTTPStatus.OK, news, "application/json")
            return self._reply(HTTPStatus.NOT_FOUND)

        def _reply(
            self, status: HTTPStatus, body: bytes = b"", kind: str = "text/plain"
        ) -> None:
            self.send_response(status)
            if status != HTTPStatus.NO_CONTENT:
                self.send_header("Content-Type", f"{kind}; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            """Keep the requests out of the terminal."""

    return Handler
