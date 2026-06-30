"""Side-by-side line-art backend comparison on real anime images.

Runs every backend on each input and writes a labelled montage:
    columns: input | fallback | anime2sketch | anilines:basic | anilines:detail
    one row per input image.

Usage:  python scripts/compare_backends.py img1.png img2.jpg ... [--size 512] [--out outputs/compare.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

import numpy as np
import torch
from PIL import Image, ImageDraw

from senga.lineart import extract_lineart

COLUMNS = [
    ("input", None),
    ("fallback", dict(backend="fallback")),
    ("anime2sketch", dict(backend="anime2sketch")),
    ("anilines:basic", dict(backend="anilines", anilines_mode="basic")),
    ("anilines:detail", dict(backend="anilines", anilines_mode="detail")),
]


def _to_gray_rgb(arr: np.ndarray) -> Image.Image:
    """float [0,1] line map -> RGB PIL (paper white, ink black)."""
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", type=str, default="outputs/compare_backends.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    s, pad, label_h = args.size, 8, 22
    cells: list[list[Image.Image]] = []

    for img_path in args.images:
        row: list[Image.Image] = []
        for name, kw in COLUMNS:
            if kw is None:
                cell = Image.open(img_path).convert("RGB").resize((s, s), Image.BICUBIC)
            else:
                print(f"  {Path(img_path).name:14s} -> {name}")
                arr = extract_lineart(img_path, size=s, device=device, **kw)
                cell = _to_gray_rgb(arr)
            row.append(cell)
        cells.append(row)

    cols, rows = len(COLUMNS), len(cells)
    W = cols * s + (cols + 1) * pad
    H = rows * (s + label_h) + (rows + 1) * pad
    montage = Image.new("RGB", (W, H), (235, 235, 235))
    draw = ImageDraw.Draw(montage)

    for r, row in enumerate(cells):
        y = pad + r * (s + label_h + pad)
        for c, cell in enumerate(row):
            x = pad + c * (s + pad)
            draw.text((x + 2, y), COLUMNS[c][0], fill=(0, 0, 0))
            montage.paste(cell, (x, y + label_h))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    montage.save(out)
    print(f"saved {out.resolve()}  ({W}x{H})")


if __name__ == "__main__":
    main()
