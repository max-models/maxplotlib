---
title: Live figures
description: Follow a run in the browser with figures that update in place, and convert any Matplotlib figure to an interactive one.
---

`maxplotlib.live.LivePage` is a page in the browser whose figures are replaced while a script
goes on. The zoom and the legend entries you hid stay as they are.

```python
import matplotlib.pyplot as plt

from maxplotlib.live import LivePage

with LivePage("Relaxation") as page:
    page.open()
    energy = []
    for step in range(200):
        energy.append(advance())  # the work of your script
        fig, ax = plt.subplots()
        ax.plot(energy)
        page.show({"energy": fig}, status=f"step {step}")
        plt.close(fig)
```

`show` takes one figure, a list, or a dict of name to figure. They can be Matplotlib figures,
canvases or Plotly figures. Give the figures names: a figure keeps its place and zoom by its name.

The page needs no internet, and only this machine can open it. Once the script has ended, an open
page keeps its last figures and says that the connection is gone.

## Another machine

For a script on another machine, choose the port there, `LivePage("Relaxation", port=8765)`, and
forward it from your own:

```bash
ssh -L 8765:127.0.0.1:8765 <machine>
```

Then open `http://127.0.0.1:8765/`.

## Interactive Matplotlib figures

The page converts Matplotlib figures with `figure_to_plotly`, which also works by itself:

```python
from maxplotlib.backends.plotly import animation_to_plotly, figure_to_plotly

figure_to_plotly(fig).write_html("figure.html")
animation_to_plotly(animation).write_html("film.html")  # with a slider
```

It converts the drawing as it is: lines, markers, bars, meshes, images, contours, quivers,
colorbars, legends, log and twin axes, annotations. It leaves out anything else with a
`PlotlyConversionWarning`, and with `strict=True` it raises instead. To edit a figure and draw it
with every backend, import it into a canvas instead (see
[Matplotlib import](/maxplotlib/guides/matplotlib-import/)).
