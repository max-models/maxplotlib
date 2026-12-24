"""Matplotlib's numbers for dates and names, turned back into what they stand for."""

import datetime

import numpy as np
from matplotlib.dates import num2date


class Units:
    """What the numbers along an axis stand for, read from the ``arrays`` drawn there."""

    def __init__(self, arrays):
        arrays = [np.ravel(np.asarray(array)) for array in arrays]
        self.first = next((array[0] for array in arrays if array.size), None)
        self._names = []
        if self.are_names:  # numbered in the order they come
            self._names = list(dict.fromkeys(n for array in arrays for n in array))

    @property
    def are_dates(self):
        return isinstance(self.first, (datetime.date, np.datetime64))

    @property
    def are_names(self):
        return isinstance(self.first, str)

    def values(self, numbers):
        """Numbers of Matplotlib as dates in the time zone of the data, names, or numbers."""
        if self.are_dates:
            zone = getattr(self.first, "tzinfo", None)
            return [
                None
                if np.isnan(number)
                else num2date(number, tz=zone).replace(tzinfo=None)
                for number in numbers
            ]
        if self.are_names:
            if np.any(numbers != np.round(numbers)):
                raise NotImplementedError(
                    "Plotly cannot draw an area that ends between two names; use the "
                    "matplotlib backend, or pass allow_unsupported=True to skip it for "
                    "Plotly"
                )
            return [self._names[int(number)] for number in numbers]
        return np.asarray(numbers)
