"""Senga (線画) / Bézigami — anime line-art drawing AI.

Phase 1 (Mode A) pipeline:
    image -> line extraction -> diffvg stroke optimization -> ordered replay

Everything converges on one representation: an ordered set of Bézier strokes
on a coordinate canvas. See plan.md.
"""

__version__ = "0.1.0"
