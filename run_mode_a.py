#!/usr/bin/env python3
"""Mode A entrypoint: image -> line art -> diffvg strokes -> replay animation.

Usage:
    python run_mode_a.py path/to/anime_image.png
    python run_mode_a.py input.png --out outputs/draw.mp4 --strokes 256 --iters 500

This proves the core (plan.md, Phase 1). Requires diffvg installed — see README.
Two functions are left for you to implement before it runs end-to-end:
    senga/core/strokes.py  : _seed_points     (stroke seeding strategy)
    senga/replay.py        : order_strokes    (drawing order)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from senga.config import DEFAULT, OUTPUT_DIR
from senga.lineart import extract_lineart
from senga.core import optimize_strokes
from senga.replay import render_replay


def main() -> None:
    ap = argparse.ArgumentParser(description="Senga Mode A — draw anime line art with strokes")
    ap.add_argument("image", type=str, help="input anime image")
    ap.add_argument("--out", type=str, default=str(OUTPUT_DIR / "mode_a_replay.mp4"))
    ap.add_argument("--strokes", type=int, default=DEFAULT.strokes.num_strokes)
    ap.add_argument("--iters", type=int, default=DEFAULT.optim.iterations)
    ap.add_argument("--canvas", type=int, default=DEFAULT.optim.canvas_size)
    ap.add_argument("--backend", type=str, default=DEFAULT.line_backend,
                    choices=["anime2sketch", "anilines", "fallback"])
    ap.add_argument("--anilines-mode", type=str, default=DEFAULT.anilines_mode,
                    choices=["basic", "detail"], help="AniLines variant (backend=anilines)")
    args = ap.parse_args()

    cfg = DEFAULT
    cfg.strokes.num_strokes = args.strokes
    cfg.optim.iterations = args.iters
    cfg.optim.canvas_size = args.canvas
    cfg.line_backend = args.backend

    # diffvg runs CPU when CUDA is absent; extract on the same device.
    import torch
    device = "cuda" if (cfg.optim.device == "cuda" and torch.cuda.is_available()) else "cpu"

    print(f"[1/3] extracting line art ({args.backend}) from {args.image} ...")
    target = extract_lineart(args.image, size=args.canvas, backend=args.backend,
                             device=device, anilines_mode=args.anilines_mode)

    print(f"[2/3] optimizing {args.strokes} strokes for {args.iters} iters ...")

    def progress(step: int, loss: float) -> None:
        if step % 50 == 0:
            print(f"    step {step:4d}  loss {loss:.5f}")

    strokeset = optimize_strokes(target, cfg.strokes, cfg.optim, on_step=progress)

    print(f"[3/3] rendering replay -> {args.out} ...")
    out = render_replay(strokeset, args.out, cfg.replay)
    print(f"done: {Path(out).resolve()}")


if __name__ == "__main__":
    main()
