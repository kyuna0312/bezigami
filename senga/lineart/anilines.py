"""AniLines line-art backend.

An anime-specialised U-Net (zhenglinpan/AniLines) that extracts clean lineart.
Architecture vendored verbatim from that repo so we can load its pretrained
weights without importing the repo's CUDA-flavoured inference loop.

Two modes:
  - "basic"  : 3-channel RGB input (sharpened). Weights: basic.pth.
  - "detail" : 2-channel (gray + Sobel magnitude). Weights: detail.pth. Finer.

Upstream: https://github.com/zhenglinpan/AniLines-Anime-Lineart-Extractor

Weights: drop basic.pth / detail.pth at  weights/AniLines/weights/
(`scripts/fetch_lineart_weights.sh` automates the download).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance

from ..config import WEIGHTS_DIR

_WEIGHTS_DIR = WEIGHTS_DIR / "AniLines" / "weights"
_MODEL_CACHE: dict[tuple[str, str], "LineExtractor"] = {}


# --- vendored architecture (AniLines/network/line_extractor.py) -------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, in_ch // 2)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy = x2.size()[2] - x1.size()[2]
        dx = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class LineExtractor(nn.Module):
    def __init__(self, chan_in, chan_out, bilinear=False):
        super().__init__()
        self.inc = DoubleConv(chan_in, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, chan_out)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


# --- public API --------------------------------------------------------------
def _weights_path(mode: str) -> Path:
    return _WEIGHTS_DIR / f"{mode}.pth"


def is_available(mode: str = "basic") -> bool:
    return _weights_path(mode).is_file()


def _load_model(mode: str, device: str) -> LineExtractor:
    key = (mode, device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    in_ch = 3 if mode == "basic" else 2
    net = LineExtractor(in_ch, 1, bilinear=True)
    state = torch.load(_weights_path(mode), map_location=device, weights_only=True)
    net.load_state_dict(state)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    _MODEL_CACHE[key] = net
    return net


def _preprocess(rgb: np.ndarray, mode: str) -> torch.Tensor:
    """Match AniLines/infer.py preprocessing for the chosen mode."""
    if mode == "basic":
        sharp = np.array(ImageEnhance.Sharpness(Image.fromarray(rgb)).enhance(6.0))
        t = torch.from_numpy(sharp).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return t
    # detail: grayscale + Sobel magnitude as a 2-channel input
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sx, sy)
    sobel = 255 - cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8UC1)
    g = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).float() / 255.0
    s = torch.from_numpy(sobel).unsqueeze(0).unsqueeze(0).float() / 255.0
    return torch.cat([g, s], dim=1)


def extract(path: str | Path, size: int, mode: str = "basic", device: str = "cpu") -> np.ndarray:
    """Run AniLines -> (size, size) float32 in [0,1], 0 = ink, 1 = paper.

    Raises FileNotFoundError if the mode's weights are missing.
    """
    if not is_available(mode):
        raise FileNotFoundError(f"AniLines '{mode}' weights not found at {_weights_path(mode)}")

    rgb = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC))
    x = _preprocess(rgb, mode).to(device)

    # pad to a multiple of 8 (reflect), crop the prediction back
    _, _, H, W = x.shape
    pad_h, pad_w = (8 - H % 8) % 8, (8 - W % 8) % 8
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

    net = _load_model(mode, device)
    with torch.no_grad():
        pred = net(x)[:, :, :H, :W]
    sketch = pred[0, 0].cpu().numpy()  # ~[0,1], 1 = paper, 0 = ink
    return np.clip(sketch, 0.0, 1.0).astype(np.float32)
