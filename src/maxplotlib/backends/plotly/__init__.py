"""The Plotly backend, and the conversion of drawn Matplotlib figures to Plotly.

See :func:`figure_to_plotly` and :func:`animation_to_plotly`.
"""

from .convert import (
    PlotlyConversionWarning,
    animation_to_plotly,
    bare,
    colorscale,
    figure_to_plotly,
    get_math,
    hover_label,
    mathjax_source,
    plotly_text,
    rgba,
    set_math,
)

__all__ = [
    "PlotlyConversionWarning",
    "animation_to_plotly",
    "bare",
    "colorscale",
    "figure_to_plotly",
    "get_math",
    "hover_label",
    "mathjax_source",
    "plotly_text",
    "rgba",
    "set_math",
]
