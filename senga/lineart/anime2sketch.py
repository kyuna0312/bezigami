"""Anime2Sketch line-art backend.

A pix2pix UNet generator (Mukosame/Anime2Sketch, MIT) that maps an anime image
to a clean sketch. The architecture below is vendored verbatim from that repo so
we can load its pretrained `netG.pth` without importing the repo's CUDA-flavoured
inference code. We only need the "default" model.

Upstream: https://github.com/Mukosame/Anime2Sketch  (MIT License)

Weights: drop `netG.pth` at  weights/Anime2Sketch/weights/netG.pth
(`scripts/fetch_lineart_weights.sh` automates the download).
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from ..config import WEIGHTS_DIR

# num_downs=8 -> input must be divisible by 2**8 for the bottleneck to reach 1x1.
_DOWNSAMPLE_MULTIPLE = 256
_WEIGHTS = WEIGHTS_DIR / "Anime2Sketch" / "weights" / "netG.pth"

_MODEL_CACHE: dict[str, "UnetGenerator"] = {}


# --- vendored architecture (Anime2Sketch/model.py) --------------------------
class UnetGenerator(nn.Module):
    """U-Net generator, built recursively from the innermost block out."""

    def __init__(self, input_nc, output_nc, num_downs, ngf=64,
                 norm_layer=nn.BatchNorm2d, use_dropout=False):
        super().__init__()
        block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=None,
                                        norm_layer=norm_layer, innermost=True)
        for _ in range(num_downs - 5):
            block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=block,
                                            norm_layer=norm_layer, use_dropout=use_dropout)
        block = UnetSkipConnectionBlock(ngf * 4, ngf * 8, input_nc=None, submodule=block, norm_layer=norm_layer)
        block = UnetSkipConnectionBlock(ngf * 2, ngf * 4, input_nc=None, submodule=block, norm_layer=norm_layer)
        block = UnetSkipConnectionBlock(ngf, ngf * 2, input_nc=None, submodule=block, norm_layer=norm_layer)
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=block,
                                             outermost=True, norm_layer=norm_layer)

    def forward(self, x):
        return self.model(x)


class UnetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc=None, submodule=None,
                 outermost=False, innermost=False, norm_layer=nn.BatchNorm2d, use_dropout=False):
        super().__init__()
        self.outermost = outermost
        if isinstance(norm_layer, functools.partial):
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            model = [downconv] + [submodule] + [uprelu, upconv, nn.Tanh()]
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            model = [downrelu, downconv] + [uprelu, upconv, upnorm]
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]
            model = down + [submodule] + up + ([nn.Dropout(0.5)] if use_dropout else [])
        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        return torch.cat([x, self.model(x)], 1)


# --- public API --------------------------------------------------------------
def is_available() -> bool:
    """True if the pretrained weights are present."""
    return _WEIGHTS.is_file()


def _load_model(device: str) -> UnetGenerator:
    if device in _MODEL_CACHE:
        return _MODEL_CACHE[device]
    norm = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    net = UnetGenerator(3, 1, 8, 64, norm_layer=norm, use_dropout=False)
    ckpt = torch.load(_WEIGHTS, map_location=device, weights_only=True)
    # checkpoints saved under DataParallel carry a 'module.' prefix
    ckpt = {k.replace("module.", ""): v for k, v in ckpt.items()}
    net.load_state_dict(ckpt)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    _MODEL_CACHE[device] = net
    return net


def extract(path: str | Path, size: int, device: str = "cpu") -> np.ndarray:
    """Run Anime2Sketch -> (size, size) float32 in [0,1], 0 = ink, 1 = paper.

    Raises FileNotFoundError if weights are missing (caller decides the fallback).
    """
    if not is_available():
        raise FileNotFoundError(f"Anime2Sketch weights not found at {_WEIGHTS}")

    # the net needs a side that's a multiple of 256; run there, resize result to `size`.
    run = max(_DOWNSAMPLE_MULTIPLE, round(size / _DOWNSAMPLE_MULTIPLE) * _DOWNSAMPLE_MULTIPLE)
    img = Image.open(path).convert("RGB").resize((run, run), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0          # HWC [0,1]
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # 1,3,H,W
    x = (x - 0.5) / 0.5                                       # normalize to [-1,1]
    x = x.to(device)

    net = _load_model(device)
    with torch.no_grad():
        out = net(x)                                         # 1,1,H,W in [-1,1] (Tanh)
    sketch = (out[0, 0].cpu().numpy() + 1.0) / 2.0           # [0,1], 1 = paper

    if sketch.shape != (size, size):
        sketch = np.asarray(
            Image.fromarray((sketch * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
            dtype=np.float32,
        ) / 255.0
    return np.clip(sketch, 0.0, 1.0).astype(np.float32)
