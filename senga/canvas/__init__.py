"""Coordinate canvas — shared surface where AI strokes and human strokes live.

Phase 2 is implemented as a web app under ``senga/web`` (FastAPI + a browser
``<canvas>``): the AI's ordered Mode A strokes and the human's pen strokes share
one ``StrokeSet`` JSON (see ``senga/strokeset_io.py``). Launch it with
``python run_web.py``.

The key idea holds: a human pen stroke is the same kind of object as an AI
Bézier stroke, so both append to one stroke list.
"""
