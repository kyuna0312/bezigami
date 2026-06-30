#!/usr/bin/env python3
"""Mode B entrypoint: text -> image -> line art -> diffvg strokes -> replay.

Usage:
    python run_mode_b.py "a girl, anime line art"
    python run_mode_b.py "a cat" --t2i-backend fallback --strokes 120 --iters 80 --canvas 384

Reuses the Mode A pipeline; only the first step (text -> image) is new. The
'fallback' t2i backend needs no model download (offline). Real anime generation
needs the 'diffusers' backend + a GPU (see notebooks/03_mode_b.ipynb).
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from senga.config import DEFAULT, OUTPUT_DIR
from senga.text2img import generate
from senga.lineart import extract_lineart
from senga.core import optimize_strokes
from senga.replay import render_replay


def main() -> None:
    ap = argparse.ArgumentParser(description="Senga Mode B — draw anime line art from text")
    ap.add_argument("prompt", type=str, help="text prompt")
    ap.add_argument("--out", type=str, default=str(OUTPUT_DIR / "mode_b_replay.mp4"))
    ap.add_argument("--strokes", type=int, default=DEFAULT.strokes.num_strokes)
    ap.add_argument("--iters", type=int, default=DEFAULT.optim.iterations)
    ap.add_argument("--canvas", type=int, default=DEFAULT.optim.canvas_size)
    ap.add_argument("--line-backend", type=str, default=DEFAULT.line_backend,
                    choices=["anime2sketch", "anilines", "fallback"])
    ap.add_argument("--anilines-mode", type=str, default=DEFAULT.anilines_mode,
                    choices=["basic", "detail"])
    ap.add_argument("--t2i-backend", type=str, default=DEFAULT.text2img.backend,
                    choices=["diffusers", "fallback"])
    ap.add_argument("--seed", type=int, default=DEFAULT.text2img.seed)
    args = ap.parse_args()

    import torch
    device = "cuda" if (DEFAULT.optim.device == "cuda" and torch.cuda.is_available()) else "cpu"

    print(f"[1/4] generating image ({args.t2i_backend}) for: {args.prompt!r} ...")
    img = generate(args.prompt, size=args.canvas, backend=args.t2i_backend,
                   device=device, seed=args.seed)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).save(tmp.name)
    tmp.close()

    try:
        print(f"[2/4] extracting line art ({args.line_backend}) ...")
        target = extract_lineart(tmp.name, size=args.canvas, backend=args.line_backend,
                                 device=device, anilines_mode=args.anilines_mode)

        print(f"[3/4] optimizing {args.strokes} strokes for {args.iters} iters ...")

        def progress(step: int, loss: float) -> None:
            if step % 50 == 0:
                print(f"    step {step:4d}  loss {loss:.5f}")

        cfg = DEFAULT
        cfg.strokes.num_strokes = args.strokes
        cfg.optim.iterations = args.iters
        cfg.optim.canvas_size = args.canvas
        strokeset = optimize_strokes(target, cfg.strokes, cfg.optim, on_step=progress)

        print(f"[4/4] rendering replay -> {args.out} ...")
        out = render_replay(strokeset, args.out, cfg.replay)
    finally:  # the generated image is a one-shot temp — never orphan it
        Path(tmp.name).unlink(missing_ok=True)
    print(f"done: {Path(out).resolve()}")


if __name__ == "__main__":
    main()
