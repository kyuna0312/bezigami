"""Coordinate canvas — shared surface where AI strokes and human strokes live.

Phase 2 territory (interactive collaborative canvas, Django Channels). Stubbed
now so the package layout is stable. The key idea: a human pen stroke is the
same kind of object as an AI Bézier stroke, so both append to one StrokeSet.
"""
