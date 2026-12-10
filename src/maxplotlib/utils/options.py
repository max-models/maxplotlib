import difflib
from typing import Literal, get_args

Backends = Literal["matplotlib", "plotly", "plotext", "tikzfigure"]


def check_backend(backend: str) -> None:
    """Raise a ``ValueError`` when ``backend`` is not one of ``Backends``.

    Parameters
    ----------
    backend : str
        The backend name given by the caller.

    Raises
    ------
    ValueError
        If ``backend`` is not a valid backend; the message names it, the
        valid backends and the closest match.
    """
    valid = get_args(Backends)
    if backend in valid:
        return
    message = f"Invalid backend {backend!r}; valid backends are {', '.join(valid)}."
    close = difflib.get_close_matches(str(backend), valid, n=1, cutoff=0.5)
    if close:
        message += f" Did you mean {close[0]!r}?"
    raise ValueError(message)
