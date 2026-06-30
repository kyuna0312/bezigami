"""Replay: turn the finished StrokeSet into a 'being-drawn' animation.

The optimizer produces strokes all at once. To get the *drawing process* —
the whole point of this project — we reveal them one batch at a time in a
chosen order and render each partial state to a video frame.

This file has ONE meaningful decision for you: the drawing ORDER
(`order_strokes`). See the TODO below.
"""

from __future__ import annotations

from pathlib import Path

import imageio
import numpy as np
import torch

from .config import ReplayConfig
from .core.strokes import StrokeSet


def order_strokes(strokeset: StrokeSet) -> list[int]:
    """Return stroke indices in the order they should be 'drawn'.

    TODO(you): implement the drawing order — this defines how the animation
    *feels*, so it's a creative/UX decision, not just plumbing.

    Why it matters: a human artist doesn't draw in random order. They block in
    big shapes first, then add detail; or work top-to-bottom; or outline before
    interior. The order you pick is what makes the replay read as "drawing"
    instead of "noise resolving."

    Options to consider:
      (a) Longest-stroke-first — big structural lines, then fine detail.
          (length = summed distance between a stroke's control points.)
      (b) Top-to-bottom — sort by mean y of each stroke's control points.
      (c) Darkest/widest first — sort by stroke width or opacity.
      (d) Left-to-right, or a hand-drawn-ish hybrid of the above.

    Args:
        strokeset: the optimized StrokeSet. Per-stroke data you can use:
                   strokeset.points[i]  -> (control_points, 2) tensor of coords
                   strokeset.widths[i]  -> scalar tensor
                   strokeset.colors[i]  -> (4,) RGBA tensor

    Returns:
        A list of all stroke indices (a permutation of range(len(points))).

    Default impl: longest-stroke-first (option a). Big structural lines are laid
    down before fine detail, which reads like an artist blocking in a figure.
    """
    lengths = []
    for pts in strokeset.points:
        p = pts.detach().cpu().numpy()
        seg = np.diff(p, axis=0)                  # vectors between consecutive control points
        lengths.append(float(np.linalg.norm(seg, axis=1).sum()))
    return sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)


def _render_subset(strokeset: StrokeSet, indices: list[int], canvas_size: int) -> np.ndarray:
    """Render only the given stroke indices -> (H, W, 3) uint8 RGB frame."""
    import pydiffvg

    shapes = [strokeset.shapes[i] for i in indices]
    groups = []
    for new_id, i in enumerate(indices):
        g = strokeset.shape_groups[i]
        groups.append(
            pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([new_id]),
                fill_color=None,
                stroke_color=g.stroke_color,
            )
        )
    scene = pydiffvg.RenderFunction.serialize_scene(canvas_size, canvas_size, shapes, groups)
    img = pydiffvg.RenderFunction.apply(canvas_size, canvas_size, 2, 2, 0, None, *scene)
    rgb, alpha = img[..., :3], img[..., 3:4]
    comp = rgb * alpha + torch.ones_like(rgb) * (1 - alpha)
    return (comp.clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8)


def render_replay(strokeset: StrokeSet, out_path: str | Path, cfg: ReplayConfig) -> Path:
    """Render the drawing process to an mp4/gif and return the output path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = order_strokes(strokeset)
    cs = strokeset.canvas_size

    frames: list[np.ndarray] = []
    revealed: list[int] = []
    for i in order:
        revealed.append(i)
        if len(revealed) % cfg.strokes_per_frame == 0:
            frames.append(_render_subset(strokeset, list(revealed), cs))

    final = _render_subset(strokeset, order, cs)
    frames.extend([final] * cfg.hold_frames)

    if cfg.output_format == "gif":
        imageio.mimsave(out_path, frames, duration=1.0 / cfg.fps)
    else:
        imageio.mimsave(out_path, frames, fps=cfg.fps)
    return out_path
