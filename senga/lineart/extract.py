"""Turn an input image into a clean line-art target for diffvg to chase.

Three backends, selected by `backend`:
  - "anilines"     -> AniLines anime-specialised U-Net      (senga/lineart/anilines.py)
  - "anime2sketch" -> Mukosame/Anime2Sketch pix2pix U-Net   (senga/lineart/anime2sketch.py)
  - "fallback"     -> cv2 morphological-gradient edge map (no weights, always works)

The neural backends need pretrained weights (see scripts/fetch_lineart_weights.sh).
If the requested backend's weights are missing — or torch/the model errors — we
log a warning and fall back to the cv2 edge map so the pipeline still runs.

All backends return a (size, size) float32 array in [0,1]; 0 = ink, 1 = paper.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from PIL import Image


def _load_gray(path: str | Path, size: int) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def _edge_fallback(gray: np.ndarray) -> np.ndarray:
    """No-weights baseline: morphological gradient -> inverted line map.

    Returns float array in [0,1] where 0 = black line, 1 = white paper.
    Good enough to prove the diffvg loop; a neural backend gives real quality.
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


def extract_lineart(
    path: str | Path,
    size: int = 512,
    backend: str = "anilines",
    device: str = "cpu",
    anilines_mode: str = "basic",
) -> np.ndarray:
    """Extract a line-art target as (size, size) float32 in [0,1]; 0 = ink, 1 = paper.

    A neural backend that can't run (missing weights, import/runtime error) degrades
    gracefully to the cv2 edge map, with a warning naming the reason.
    """
    if backend == "fallback":
        return _edge_fallback(_load_gray(path, size))

    try:
        if backend == "anime2sketch":
            from . import anime2sketch
            return anime2sketch.extract(path, size, device=device)
        if backend == "anilines":
            from . import anilines
            return anilines.extract(path, size, mode=anilines_mode, device=device)
        raise ValueError(f"unknown line-art backend: {backend!r}")
    except FileNotFoundError as e:
        warnings.warn(f"{backend}: {e}. Falling back to cv2 edge map. "
                      f"Run scripts/fetch_lineart_weights.sh to enable it.")
    except Exception as e:  # noqa: BLE001 — any model/runtime error must not kill the pipeline
        warnings.warn(f"{backend} failed ({type(e).__name__}: {e}). Falling back to cv2 edge map.")

    return _edge_fallback(_load_gray(path, size))
