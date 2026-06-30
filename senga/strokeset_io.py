"""Serialize a StrokeSet to/from the canvas JSON interchange.

A stroke = {id, source, points, width, color}. AI strokes carry 4 cubic Bézier
control points; human strokes carry an N-point polyline. Same schema for both —
that is the shared-canvas thesis. Coordinates are canvas pixels; colors are
floats in [0,1].
"""

from __future__ import annotations

_STROKE_KEYS = {"id", "source", "points", "width", "color"}


def strokeset_to_json(strokeset, *, source: str = "ai") -> dict:
    """Convert a diffvg StrokeSet into {"canvas": int, "strokes": [...]}."""
    strokes = []
    for i, (pts, w, c) in enumerate(zip(strokeset.points, strokeset.widths, strokeset.colors)):
        strokes.append({
            "id": i,
            "source": source,
            "points": pts.detach().cpu().tolist(),
            "width": float(w.detach().cpu()),
            "color": [float(v) for v in c.detach().cpu().tolist()],
        })
    return {"canvas": int(strokeset.canvas_size), "strokes": strokes}


def strokes_from_json(data: dict) -> list[dict]:
    """Validate and return the stroke list from a draw payload."""
    if not isinstance(data, dict) or "strokes" not in data:
        raise ValueError("payload missing 'strokes'")
    strokes = data["strokes"]
    if not isinstance(strokes, list):
        raise ValueError("'strokes' must be a list")
    for s in strokes:
        if not isinstance(s, dict) or not _STROKE_KEYS.issubset(s):
            raise ValueError(f"stroke missing keys {_STROKE_KEYS}: {s}")
    return strokes
