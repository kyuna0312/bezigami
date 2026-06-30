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

# 3. diffvg — NOT on PyPI, build from source AFTER torch.
#    Use the helper script: it clones diffvg and applies the patches needed for
#    modern CMake (>=3.27) and Python 3.11+ (the upstream 2020 build fails there).
./scripts/build_diffvg.sh              # CPU build
# DIFFVG_CUDA=1 ./scripts/build_diffvg.sh   # GPU build (needs CUDA toolkit)
```

> The script applies three fixes upstream diffvg needs today (verified on
> CMake 3.28 + Python 3.12): a CMake-policy-minimum flag, dropping the removed
> `find_package(PythonLibs)`, and bumping the vendored pybind11 (2.6.0 → 2.13.6,
> since 2.6 breaks on Python 3.11+). It also installs `pydiffvg`'s runtime deps
> (`cssutils`, `svgpathtools`, `matplotlib`).
>
> diffvg runs **CPU-only** (slower) when CUDA isn't available — the pipeline
> falls back automatically. The cloned `diffvg/` tree is git-ignored.

### Line-art backends
Three are wired in `senga/lineart/`, chosen with `--backend`:

| backend | what | weights |
|---|---|---|
| `anilines` (default) | [AniLines](https://github.com/zhenglinpan/AniLines-Anime-Lineart-Extractor) anime-specialised U-Net. `--anilines-mode basic\|detail`. | `basic.pth` / `detail.pth` |
| `anime2sketch` | [Anime2Sketch](https://github.com/Mukosame/Anime2Sketch) pix2pix U-Net (MIT). | `netG.pth` |
| `fallback` | cv2 morphological-gradient edge map. | none — always works |

The two neural backends' architectures are **vendored** into `senga/lineart/`
(`anilines.py`, `anime2sketch.py`) so we load only the pretrained `.pth`, no
repo imports. Fetch the weights (Google Drive, via `gdown`):

```bash
./scripts/fetch_lineart_weights.sh            # all backends
./scripts/fetch_lineart_weights.sh anilines   # just AniLines
```

If a backend's weights are missing or the model errors, `extract_lineart` logs a
warning and **degrades to the cv2 fallback** so the pipeline never hard-fails.
The `weights/` tree (repos + `.pth`) is git-ignored.

---

## Run

```bash
python run_mode_a.py path/to/anime.png --out outputs/draw.mp4
# options: --strokes 256  --iters 500  --canvas 512
#          --backend anilines|anime2sketch|fallback  --anilines-mode basic|detail
```

## Phase 2 — collaborative canvas (web)

AI draws, you finish. A FastAPI app runs Mode A in the background and streams the
ordered strokes to a browser canvas; you then draw/erase strokes on the same
surface and export SVG/PNG.

```bash
python run_web.py            # http://127.0.0.1:8000
```

Pick an image (Mode A) **or type a prompt and click Generate** (Mode B —
`fallback` Gen needs no download; `diffusers` Gen needs a GPU, see
`notebooks/03_mode_b.ipynb`). Choose a line backend (`fallback` needs no weights), click **Draw**,
watch the strokes replay, then add your own. AI strokes and human strokes share
one representation (`senga/strokeset_io.py`). Design + plan live under
`docs/superpowers/`.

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
- **Phase 1**: Mode A MVP (this scaffold).
- **Phase 2**: collaborative coordinate canvas, web (`run_web.py`).
- **Phase 3** ← here: Mode B — text → scaffold → canvas (`run_mode_b.py`).
- Phase 4: interactive AI assist (AniFaceDrawing / Sketch-RNN).
- Phase 5: deploy — HF Space demo → Django + Celery + Channels.
