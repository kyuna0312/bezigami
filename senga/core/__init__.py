"""Core representation + diffvg optimization.

strokes.py  : Bézier stroke set, init + (de)serialization
optimize.py : the differentiable rendering loop that fits strokes to a target
"""

from .strokes import StrokeSet
from .optimize import optimize_strokes

__all__ = ["StrokeSet", "optimize_strokes"]
