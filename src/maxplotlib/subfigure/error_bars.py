"""The error bars of ``errorbar`` as Matplotlib draws them, for the backends that draw their own."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

#: The keywords for a lower and an upper limit along each axis.
LIMITS = {"x": ("xlolims", "xuplims"), "y": ("lolims", "uplims")}


def draws_bars_only(kwargs):
    """Whether the format string is ``"none"``: no line and no markers."""
    fmt = kwargs.get("fmt")
    return isinstance(fmt, str) and fmt.lower() == "none"


def _shown(every, count):
    """Which points have error bars: ``errorevery`` is a step, ``(start, step)`` or an index."""
    if isinstance(every, Integral):
        every = (0, every)
    if isinstance(every, tuple) and len(every) == 2:
        every = slice(every[0], None, every[1])
    shown = np.zeros(count, dtype=bool)
    shown[every] = True
    return shown


@dataclass
class ErrorBars:
    """The error bars along one axis, with one value per point.

    ``lower`` and ``upper`` are the lengths of the two sides, NaN at a point without a bar. An
    arrow in ``lower_arrows`` or ``upper_arrows`` ends that side.
    """

    lower: np.ndarray
    upper: np.ndarray
    lower_arrows: np.ndarray
    upper_arrows: np.ndarray

    @property
    def is_symmetric(self):
        return np.array_equal(self.lower, self.upper, equal_nan=True)

    @property
    def total(self):
        """The length of both sides together, 0 without a bar."""
        return np.nan_to_num(self.lower + self.upper)


def error_bars(line, axis):
    """The :class:`ErrorBars` of an ``errorbar`` entry along ``axis``, ``None`` without."""
    errors, kwargs = line.get(f"{axis}err"), line["kwargs"]
    if errors is None:
        return None
    count = np.size(line[axis])
    errors = np.asarray(errors, dtype=float)
    try:
        lower, upper = np.broadcast_to(errors, (2, count))
    except ValueError:
        raise ValueError(
            f"{axis}err must be one number, one per point or two rows of them, "
            f"got the shape {errors.shape} for {count} points"
        ) from None
    if np.any(errors < 0):
        raise ValueError(f"{axis}err must not contain negative values")
    shown = _shown(kwargs.get("errorevery", 1), count)
    shown &= np.isfinite(lower) & np.isfinite(upper)
    is_lower, is_upper = (
        np.broadcast_to(kwargs.get(name, False), count).astype(bool)
        for name in LIMITS[axis]
    )
    # A lower limit has only the upper side: the value can be larger
    return ErrorBars(
        lower=np.where(shown, np.where(is_lower, 0.0, lower), np.nan),
        upper=np.where(shown, np.where(is_upper, 0.0, upper), np.nan),
        lower_arrows=is_upper & shown,
        upper_arrows=is_lower & shown,
    )
