"""Bézier stroke set — the single representation everything converges on.

A StrokeSet holds N cubic Bézier paths as diffvg primitives. The optimizer
mutates the control points; the replay module reads them back in order.

This file has ONE meaningful decision left for you: how strokes are seeded
(`initialize_strokes`). See the TODO below.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..config import StrokeConfig


@dataclass
class StrokeSet:
    """Container for diffvg path + group objects and their trainable tensors.

    Attributes
    ----------
    shapes        : list[pydiffvg.Path]        — one per stroke
    shape_groups  : list[pydiffvg.ShapeGroup]  — color/width binding per stroke
    points        : list[torch.Tensor]         — trainable control points (requires_grad)
    widths        : list[torch.Tensor]         — trainable stroke widths
    colors        : list[torch.Tensor]         — trainable stroke colors (RGBA)
    canvas_size   : int
    """

    shapes: list
    shape_groups: list
    points: list
    widths: list
    colors: list
    canvas_size: int

    def trainable(self) -> list[torch.Tensor]:
        """All tensors the optimizer should update."""
        return [*self.points, *self.widths, *self.colors]


def _seed_points(cfg: StrokeConfig, canvas_size: int, target: np.ndarray | None) -> np.ndarray:
    """Return an (num_strokes, 2) array of seed (x, y) centers for each stroke.

    TODO(you): This is a real quality decision — implement the seeding strategy.

    Why it matters: diffvg does local gradient descent. Strokes seeded ON the
    target's dark pixels converge fast and cover detail; strokes seeded uniformly
    at random waste capacity on blank paper and can leave gaps. The choice
    directly shapes how clean and complete the final line art is.

    Options to consider:
      (a) Uniform random over the canvas — simplest, but wasteful.
      (b) Importance sampling: sample seeds with probability ∝ target darkness
          (more strokes where the ink is). Usually the best starting point.
      (c) Grid + jitter — even coverage, deterministic.

    Args:
        cfg:         StrokeConfig (cfg.num_strokes available)
        canvas_size: pixels per side
        target:      (H, W) float array in [0,1], 0 = ink. May be None.

    Returns:
        (cfg.num_strokes, 2) float array of seed centers in pixel coords.

    Default impl: importance sampling on target darkness (option b). Strokes are
    seeded where the ink is, so optimization capacity isn't wasted on blank
    paper. Falls back to uniform random when no target is given.
    """
    n = cfg.num_strokes
    if target is None:
        return np.random.rand(n, 2) * canvas_size

    # darkness weight: 0 = paper, 1 = ink. target is 0=ink so invert.
    weight = (1.0 - target).clip(min=0.0).astype(np.float64)
    total = weight.sum()
    if total <= 0:  # blank target -> uniform
        return np.random.rand(n, 2) * canvas_size

    flat = weight.ravel() / total
    idx = np.random.choice(flat.size, size=n, p=flat)
    ys, xs = np.unravel_index(idx, target.shape)
    # +0.5 to center on the pixel, jitter so coincident seeds diverge
    seeds = np.stack([xs, ys], axis=-1).astype(np.float32) + 0.5
    seeds += (np.random.rand(n, 2).astype(np.float32) - 0.5)
    return np.clip(seeds, 0, canvas_size - 1)


def initialize_strokes(
    cfg: StrokeConfig,
    canvas_size: int,
    target: np.ndarray | None = None,
    device: str = "cuda",
) -> StrokeSet:
    """Build a StrokeSet of randomly-shaped cubic Béziers around seed points."""
    import pydiffvg

    seeds = _seed_points(cfg, canvas_size, target)

    shapes, shape_groups = [], []
    points, widths, colors = [], [], []
    radius = cfg.init_radius * canvas_size

    for i, (cx, cy) in enumerate(seeds):
        # cubic Bézier: control_points control points, small random wiggle around seed
        offsets = (np.random.rand(cfg.control_points, 2) - 0.5) * 2 * radius
        pts = np.stack([cx, cy], axis=-1) + offsets
        pts_t = torch.tensor(pts, dtype=torch.float32, device=device).requires_grad_(True)

        # diffvg per-segment control-point count: 0=line, 1=quad, 2=cubic.
        # A single open Bézier segment of `control_points` points has
        # (control_points - 2) interior control points (the other 2 are anchors).
        num_ctrl = torch.tensor([cfg.control_points - 2], dtype=torch.int32)
        path = pydiffvg.Path(
            num_control_points=num_ctrl,
            points=pts_t,
            stroke_width=torch.tensor(cfg.width, device=device),
            is_closed=False,
        )
        width_t = torch.tensor(cfg.width, device=device).requires_grad_(True)
        # start near-black, semi-opaque; optimizer refines
        color_t = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).requires_grad_(True)

        group = pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([i]),
            fill_color=None,
            stroke_color=color_t,
        )
        shapes.append(path)
        shape_groups.append(group)
        points.append(pts_t)
        widths.append(width_t)
        colors.append(color_t)

    return StrokeSet(shapes, shape_groups, points, widths, colors, canvas_size)
