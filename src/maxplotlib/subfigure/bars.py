"""Where the bars of ``bar`` and ``barh`` stand, for the backends that draw their own."""

import numpy as np

from maxplotlib.subfigure.units import Units

DAY_IN_MS = 86_400_000


def _across(line):
    return ("x", "width") if line["plot_type"] == "bar" else ("y", "height")


def bar_thickness(line):
    """The width of the bars, in milliseconds beside dates; one number or one per bar."""
    axis, name = _across(line)
    given = line["kwargs"].get(name)
    thickness = np.asarray(0.8 if given is None else given)  # Matplotlib's
    if not Units([line[axis]]).are_dates:
        return thickness.astype(float)
    if thickness.dtype.kind in "mO":  # else a number of days
        return thickness.astype("timedelta64[us]") / np.timedelta64(1, "ms")
    return thickness.astype(float) * DAY_IN_MS


def bar_centers(line):
    """The middle of each bar, which stands beside its place with ``align="edge"``."""
    places = np.atleast_1d(line[_across(line)[0]])
    units = Units([places])
    if line["kwargs"].get("align") != "edge" or units.are_names:
        return places
    half = bar_thickness(line) / 2
    if units.are_dates:
        half = np.round(half).astype("timedelta64[ms]")
        return places.astype("datetime64[ms]") + half
    return places + half
