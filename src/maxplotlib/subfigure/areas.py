"""The corners of ``fill_between``, ``fill_betweenx`` and ``fill`` as Matplotlib computes them."""

import numpy as np
from matplotlib.figure import Figure

from maxplotlib.subfigure.units import Units
from maxplotlib.utils.plot_format import parse_plot_format


def regions_between(line):
    """The corners of each region of ``fill_between`` or ``fill_betweenx``.

    ``where`` and missing values split the area.
    """
    is_upright = line["plot_type"] == "fill_between"
    names = ("x", "y1", "y2") if is_upright else ("y", "x1", "x2")
    options = {
        name: line["kwargs"][name]
        for name in ("where", "interpolate", "step")
        if name in line["kwargs"]
    }
    axes = Figure().subplots()
    draw = axes.fill_between if is_upright else axes.fill_betweenx
    paths = draw(*(line[name] for name in names), **options).get_paths()
    units = [Units([line[names[0]]]), Units([line[name] for name in names[1:]])]
    x_units, y_units = units if is_upright else reversed(units)
    return [
        (x_units.values(path.vertices[:, 0]), y_units.values(path.vertices[:, 1]))
        for path in paths
    ]


def _polygon_arguments(args):
    """The arguments of ``fill`` for one polygon after the other, each with its format string."""
    args = list(args)
    while args:
        group = args[:2]
        del args[:2]
        if args and isinstance(args[0], str):
            group.append(args.pop(0))
        yield group


def polygons(line):
    """The corners of each polygon of ``fill`` and the color of its format string, or ``None``."""
    found = []
    axes = Figure().subplots()
    for group in _polygon_arguments(line["args"]):
        color = None
        data = group
        if len(group) > 1 and isinstance(group[-1], str):
            color = parse_plot_format(group[-1]).get("color")
            data = group[:-1]
        x_units = Units([data[0]] if len(data) == 2 else [])
        y_units = Units([data[-1]])
        for polygon in axes.fill(*group):
            x, y = polygon.get_xy().T
            found.append((x_units.values(x), y_units.values(y), color))
    return found


def joined(regions):
    """All regions as the corners of one trace, with a gap after each but the last."""
    joined_axes = []
    for parts in zip(*regions, strict=True):
        if all(isinstance(part, np.ndarray) for part in parts):
            gapped = [value for part in parts for value in (part, [np.nan])]
            joined_axes.append(np.concatenate(gapped[:-1]))
        else:
            gapped = [value for part in parts for value in (*part, None)]
            joined_axes.append(gapped[:-1])
    return joined_axes
