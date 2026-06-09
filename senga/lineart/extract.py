"""Turn an input image into a clean line-art target for diffvg to chase.

Phase-1 default uses a simple, dependency-light edge fallback so the pipeline
runs end-to-end TODAY without downloading model weights. Swap in Anime2Sketch /
AniLines once weights are in place (see README) by setting config.line_backend.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _load_gray(path: str | Path, size: int) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def _edge_fallback(gray: np.ndarray) -> np.ndarray:
    """No-weights baseline: morphological gradient -> inverted line map.

    Returns float array in [0,1] where 0 = black line, 1 = white paper.
    Good enough to prove the diffvg loop; replace with a real anime extractor
    for quality.
    """
    try:
        import cv2
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("opencv-python-headless required for the fallback extractor") from e

    g = (gray * 255).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    grad = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, kernel)
    lines = 255 - grad  # invert: edges become dark
    return lines.astype(np.float32) / 255.0


def extract_lineart(path: str | Path, size: int = 512, backend: str = "anime2sketch") -> np.ndarray:
    """Extract a line-art target.

    Returns a (size, size) float32 array in [0,1]; 0 = ink, 1 = paper.

    backend:
      "fallback"     -> cv2 edge map, no weights needed (default if others missing)
      "anime2sketch" -> Mukosame/Anime2Sketch  (TODO: wire weights)
      "anilines"     -> zhenglinpan/AniLines    (TODO: wire weights)
    """
    gray = _load_gray(path, size)

    if backend in ("anime2sketch", "anilines"):
        # TODO(weights): load the chosen model from weights/ and run inference.
        # Until weights are vendored, fall back so the pipeline still runs.
        return _edge_fallback(gray)

    return _edge_fallback(gray)
