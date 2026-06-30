"""Text -> image generation: prompt -> RGB image for the Mode A pipeline.

Backends behind `generate` (interchangeable, like senga.lineart):
  - diffusers : real SD 1.5 anime generation (GPU; lazy import)
  - fallback  : prompt text rendered on a canvas (no download; offline/CI)
"""

from .generate import generate

__all__ = ["generate"]
