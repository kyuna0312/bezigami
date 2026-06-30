"""Real text->image backend: diffusers Stable Diffusion 1.5 (anime checkpoint).

Heavy: imports torch + diffusers and downloads a multi-GB model on first use.
Kept out of the import path of the rest of the app — only loaded when
backend="diffusers" is actually requested. Runs on GPU (Kaggle/Colab); CPU
works but is minutes/image.
"""

from __future__ import annotations

import numpy as np

from ..config import DEFAULT

_PIPE = None  # module-level cache so the model loads once per process


def _pipeline(device: str):
    global _PIPE
    if _PIPE is None:
        import torch
        from diffusers import StableDiffusionPipeline

        dtype = torch.float16 if device == "cuda" else torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(
            DEFAULT.text2img.model_id, torch_dtype=dtype, safety_checker=None,
        )
        _PIPE = pipe.to(device)
    return _PIPE


def generate(prompt: str, *, size: int, device: str, seed: int,
             negative_prompt: str | None) -> np.ndarray:
    import torch

    pipe = _pipeline(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    neg = negative_prompt if negative_prompt is not None else DEFAULT.text2img.negative_prompt
    out = pipe(
        prompt, negative_prompt=neg,
        num_inference_steps=DEFAULT.text2img.steps,
        guidance_scale=DEFAULT.text2img.guidance,
        height=size, width=size, generator=gen,
    )
    img = out.images[0].convert("RGB").resize((size, size))
    return np.asarray(img, dtype=np.float32) / 255.0
