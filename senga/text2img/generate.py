"""Turn a text prompt into an RGB image for the Mode A pipeline to trace.

Backends, selected by `backend`:
  - "diffusers" -> real SD 1.5 anime generation (senga/text2img/diffusers_sd.py)
  - "fallback"  -> render the prompt text onto a white canvas (no download)

The diffusers backend needs a model download + GPU to be useful. If it can't
run (no diffusers/torch, model load error), we warn and fall back to the text
canvas so the pipeline still runs. The fallback is a test/offline aid, not an
art generator.

All backends return an RGB (size, size, 3) float32 array in [0,1].
"""

from __future__ import annotations

import warnings

import numpy as np


def _text_canvas(prompt: str, size: int) -> np.ndarray:
    """Deterministic placeholder: wrap the prompt as text inside a framed box.

    Gives extract_lineart real edges to trace, and makes the offline demo react
    to the prompt with no GPU. Same (prompt, size) -> identical array.
    """
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)

    # word-wrap to ~22 chars/line
    lines, cur = [], ""
    for word in prompt.split():
        if len(cur) + len(word) + 1 > 22:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    if cur:
        lines.append(cur)

    y = size // 4
    for line in lines:
        d.text((size // 12, y), line, fill=(20, 20, 20))
        y += max(10, size // 12)

    # a frame so the line extractor always has strong edges
    d.rectangle([size // 8, size // 8, size * 7 // 8, size * 7 // 8],
                outline=(0, 0, 0), width=max(1, size // 256))
    return np.asarray(img, dtype=np.float32) / 255.0


def generate(prompt: str, *, size: int = 512, backend: str = "fallback",
             device: str = "cpu", seed: int = 0,
             negative_prompt: str | None = None) -> np.ndarray:
    """Generate an RGB (size, size, 3) float32 image in [0,1] from a prompt.

    A real backend that can't run degrades to the text-canvas fallback, with a
    warning naming the reason.
    """
    if backend == "fallback":
        return _text_canvas(prompt, size)

    try:
        if backend == "diffusers":
            from . import diffusers_sd
            return diffusers_sd.generate(prompt, size=size, device=device,
                                         seed=seed, negative_prompt=negative_prompt)
        raise ValueError(f"unknown text2img backend: {backend!r}")
    except Exception as e:  # noqa: BLE001 — generation must not kill the pipeline
        warnings.warn(f"text2img backend {backend!r} failed "
                      f"({type(e).__name__}: {e}). Falling back to text canvas.")
        return _text_canvas(prompt, size)
