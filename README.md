# Bézigami / Senga (線画)

An anime / manga line-art **drawing** AI — it draws strokes one by one on a
coordinate canvas, rather than *generating* a finished image like text-to-image
diffusion. The value is the *drawing process* and *human creative control*.

Full design & roadmap: **[plan.md](plan.md)**.

> **Status:** Phase 1 scaffold — Mode A pipeline (image → line art → diffvg
> strokes → replay animation). Two design functions are intentionally left for
> you to implement (see [Your turn](#your-turn)).

---

## Pipeline (Mode A)

```
image ──▶ line extraction ──▶ diffvg stroke optimization ──▶ ordered replay
        (senga/lineart)        (senga/core)                  (senga/replay)
```

Everything converges on one representation: an **ordered set of Bézier strokes**
on a coordinate canvas (`senga/core/strokes.py:StrokeSet`).

## Layout

```
senga/
  config.py          # all tunables (tuned for a 4GB GPU)
  lineart/extract.py # image -> clean line-art target (cv2 fallback works today)
  core/strokes.py    # Bézier StrokeSet + initialization   ← TODO: _seed_points
  core/optimize.py   # the diffvg gradient-descent loop
  replay.py          # strokes -> "being drawn" mp4/gif    ← TODO: order_strokes
  canvas/            # (Phase 2) shared human+AI canvas — stub
run_mode_a.py        # CLI entrypoint
notebooks/           # heavy GPU work on Kaggle/Colab
```

---

## Setup

This machine: **GTX 1650, 4GB VRAM, Python 3.12**. Note plan.md says 1660/6GB —
real card is smaller, so keep `canvas_size` ≤ 512 and `num_strokes` modest, or
drop to 384/256 if you hit out-of-memory.

```bash
python3 -m venv .venv
source .venv/bin/activate

# 1. PyTorch FIRST, matched to your CUDA (see https://pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. The rest
pip install -r requirements.txt

# 3. diffvg — NOT on PyPI, build from source AFTER torch:
#    needs cmake + a C++ compiler (+ CUDA toolkit for GPU mode)
git clone --recursive https://github.com/BachiLi/diffvg
cd diffvg && python setup.py install && cd ..
```

> diffvg can be a tricky build (CMake + pybind11 + optionally CUDA). If the GPU
> build fights you, it also runs **CPU-only** (slower) — the code falls back
> automatically when CUDA isn't available.

### Line-art weights (optional, better quality)
The extractor ships with a **no-weights cv2 fallback** so the pipeline runs
immediately. For real anime line art, clone a backend into `weights/`:
- [Anime2Sketch](https://github.com/Mukosame/Anime2Sketch) (MIT, easy)
- [AniLines](https://github.com/zhenglinpan/AniLines-Anime-Lineart-Extractor) (anime-specific)

then wire it into `senga/lineart/extract.py` (marked `TODO(weights)`).

---

## Run

```bash
python run_mode_a.py path/to/anime.png --out outputs/draw.mp4
# options: --strokes 256  --iters 500  --canvas 512  --backend fallback
```

---

## Your turn

Two functions raise `NotImplementedError` on purpose — they're the real design
decisions, each ~5–10 lines:

1. **`senga/core/strokes.py:_seed_points`** — *where strokes start.*
   Importance-sample seeds on the target's dark pixels vs. uniform random.
   Shapes how cleanly/completely the line art fills in.

2. **`senga/replay.py:order_strokes`** — *the drawing order.*
   Longest-first, top-to-bottom, widest-first… defines how the replay *reads*
   as drawing. A UX/creative call.

Each function's docstring lays out the options and the recommended default.

---

## Roadmap (see plan.md §9)
- **Phase 1** ← here: Mode A MVP (this scaffold).
- Phase 2: interactive coordinate canvas (human + AI strokes).
- Phase 3: Mode B (text → scaffold → canvas).
- Phase 4: interactive AI assist (AniFaceDrawing / Sketch-RNN).
- Phase 5: deploy — HF Space demo → Django + Celery + Channels.
