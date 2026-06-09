"""The diffvg optimization loop — Mode A's engine.

Render the current strokes to a raster, compare to the line-art target, and
backprop into the stroke control points. No training data, no learned model:
the "AI" here is gradient descent over a vector representation.
"""

from __future__ import annotations

import numpy as np
import torch

from ..config import OptimConfig, StrokeConfig
from .strokes import StrokeSet, initialize_strokes


def _render(strokeset: StrokeSet, canvas_size: int) -> torch.Tensor:
    """Render StrokeSet to an (H, W, 4) RGBA tensor in [0,1] via diffvg."""
    import pydiffvg

    scene = pydiffvg.RenderFunction.serialize_scene(
        canvas_size, canvas_size, strokeset.shapes, strokeset.shape_groups
    )
    render = pydiffvg.RenderFunction.apply
    img = render(canvas_size, canvas_size, 2, 2, 0, None, *scene)
    return img


def _composite_white(rgba: torch.Tensor) -> torch.Tensor:
    """Alpha-composite RGBA over white paper -> (H, W) grayscale in [0,1]."""
    rgb, alpha = rgba[..., :3], rgba[..., 3:4]
    white = torch.ones_like(rgb)
    comp = rgb * alpha + white * (1 - alpha)
    return comp.mean(dim=-1)  # luminance-ish; line art is achromatic


def optimize_strokes(
    target: np.ndarray,
    strokes_cfg: StrokeConfig,
    optim_cfg: OptimConfig,
    on_step=None,
) -> StrokeSet:
    """Fit a StrokeSet to a line-art target.

    Args:
        target:      (H, W) float array in [0,1], 0 = ink, 1 = paper.
        strokes_cfg: stroke representation config.
        optim_cfg:   optimization loop config.
        on_step:     optional callback(step:int, loss:float) for progress/UI.

    Returns:
        The optimized StrokeSet (control points hold the final drawing).
    """
    import pydiffvg

    device = optim_cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    pydiffvg.set_use_gpu(device == "cuda")
    if device == "cuda":
        pydiffvg.set_device(torch.device("cuda"))

    cs = optim_cfg.canvas_size
    target_t = torch.tensor(target, dtype=torch.float32, device=device)

    strokeset = initialize_strokes(strokes_cfg, cs, target, device)

    # Per-parameter learning rates: coords move fast, width/color slow.
    optimizer = torch.optim.Adam(
        [
            {"params": strokeset.points, "lr": optim_cfg.lr_points},
            {"params": strokeset.widths, "lr": optim_cfg.lr_width},
            {"params": strokeset.colors, "lr": optim_cfg.lr_color},
        ]
    )

    for step in range(optim_cfg.iterations):
        optimizer.zero_grad()
        rgba = _render(strokeset, cs)
        rendered = _composite_white(rgba)
        loss = torch.nn.functional.mse_loss(rendered, target_t)
        loss.backward()
        optimizer.step()

        # keep widths positive
        with torch.no_grad():
            for w in strokeset.widths:
                w.clamp_(min=0.3)

        if on_step is not None:
            on_step(step, float(loss.detach().cpu()))

    return strokeset
