"""Central config for the Mode A pipeline.

Tuned for a 4GB GPU (GTX 1650). Bump resolution / stroke count up only if you
have headroom — diffvg memory scales with canvas size and number of strokes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
WEIGHTS_DIR = ROOT / "weights"
DATA_DIR = ROOT / "data"


@dataclass
class StrokeConfig:
    """How strokes are represented and initialized."""

    num_strokes: int = 256          # total Bézier paths to fit
    control_points: int = 4         # cubic Bézier = 4 control points per segment
    width: float = 1.5              # stroke width in px
    init_radius: float = 0.05       # spread of random init around a seed point (frac of canvas)


@dataclass
class OptimConfig:
    """diffvg optimization loop settings."""

    canvas_size: int = 512          # square canvas (px). Drop to 384/256 if OOM on 4GB.
    iterations: int = 500           # gradient steps
    lr_points: float = 1.0          # learning rate for control-point coords
    lr_width: float = 0.1           # learning rate for stroke width
    lr_color: float = 0.01          # learning rate for stroke color (black-ish for line art)
    device: str = "cuda"            # "cuda" or "cpu" — diffvg falls back to CPU (slow) if no GPU


@dataclass
class ReplayConfig:
    """How the finished strokes are turned back into a 'drawing' animation."""

    fps: int = 30
    strokes_per_frame: int = 2      # how many strokes appear per video frame
    hold_frames: int = 30           # freeze frames on the final image
    output_format: str = "mp4"      # "mp4" or "gif"


@dataclass
class Text2ImgConfig:
    """Mode B text -> image generation settings."""

    backend: str = "fallback"                  # "diffusers" | "fallback"
    model_id: str = "Linaqruf/anything-v3.0"   # SD 1.5 anime, diffusers format; overridable
    negative_prompt: str = ("lowres, worst quality, low quality, bad anatomy, "
                            "bad hands, text, error, signature, watermark")
    steps: int = 28
    guidance: float = 7.0
    seed: int = 0


@dataclass
class PipelineConfig:
    strokes: StrokeConfig = field(default_factory=StrokeConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    text2img: Text2ImgConfig = field(default_factory=Text2ImgConfig)
    # Line extractor backend: "anilines" | "anime2sketch" | "fallback".
    # Neural backends need weights (scripts/fetch_lineart_weights.sh); they fall
    # back to the cv2 edge map automatically if weights are missing.
    line_backend: str = "anilines"
    # AniLines variant when line_backend == "anilines": "basic" (3ch) | "detail" (2ch).
    anilines_mode: str = "basic"


DEFAULT = PipelineConfig()
