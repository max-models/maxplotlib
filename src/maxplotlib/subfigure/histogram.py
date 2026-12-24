"""The bars and outlines of ``hist`` as Matplotlib computes them, for the other backends."""

import datetime

import numpy as np
from matplotlib.dates import num2date

#: The options that decide where the bars stand and how high they are.
_SHAPE_OPTIONS = (
    "range",
    "density",
    "weights",
    "cumulative",
    "bottom",
    "histtype",
    "align",
    "orientation",
    "rwidth",
    "stacked",
)
_DAY_IN_MS = 86_400_000


def hist_data(x):
    """The data of ``hist``: one array, or a list with one per dataset.

    Matplotlib takes each list in a list as a dataset, but each column of a 2-D array.
    """
    if isinstance(x, (list, tuple)) and any(
        np.iterable(entry) and not isinstance(entry, str) for entry in x
    ):
        return [np.array(entry) for entry in x]
    return np.array(x)


def _first_value(x):
    for values in x if isinstance(x, list) else [np.ravel(x)]:
        if np.size(values):
            return np.ravel(values)[0]
    return None


class Histogram:
    """The shapes of the datasets of one ``hist``.

    ``axes`` are Matplotlib axes nobody sees. Names get the numbers they have there, so all
    histograms of a subplot take the same axes.
    """

    def __init__(self, axes, x, bins, kwargs):
        options = {name: kwargs[name] for name in _SHAPE_OPTIONS if name in kwargs}
        tops, _, patches = axes.hist(x, bins=bins, **options)
        self.is_horizontal = options.get("orientation") == "horizontal"
        self.has_bars = not str(options.get("histtype")).startswith("step")
        self.datasets = [patches] if np.ndim(tops) == 1 else list(patches)
        self._first = _first_value(x)
        self._axis = axes.yaxis if self.is_horizontal else axes.xaxis

    @property
    def is_dated(self):
        return isinstance(self._first, (datetime.date, np.datetime64))

    @property
    def is_named(self):
        return isinstance(self._first, str)

    def bars(self, dataset):
        """Lower and upper ends of the bars along the values, then along the counts."""
        corners = np.array([bar.get_bbox().get_points() for bar in dataset])
        corners = corners.reshape(-1, 2, 2)
        places, counts = (1, 0) if self.is_horizontal else (0, 1)
        return (
            corners[:, 0, places],
            corners[:, 1, places],
            corners[:, 0, counts],
            corners[:, 1, counts],
        )

    def outline(self, dataset):
        """The corners of a ``step`` or ``stepfilled`` histogram, values and counts."""
        (polygon,) = dataset
        x, y = polygon.get_xy().T
        return (y, x) if self.is_horizontal else (x, y)

    def dates(self, numbers):
        """Matplotlib's day numbers as dates in the time zone of the data."""
        zone = getattr(self._first, "tzinfo", None)
        return [date.replace(tzinfo=None) for date in num2date(numbers, tz=zone)]

    @staticmethod
    def milliseconds(days):
        """Plotly's unit for lengths on an axis with dates."""
        return np.asarray(days) * _DAY_IN_MS

    def names(self):
        """The number and the name of each category."""
        if not self.is_named:
            return []
        numbers = self._axis.get_major_locator()()
        names = self._axis.get_major_formatter().format_ticks(numbers)
        return list(zip(map(float, numbers), names, strict=True))
