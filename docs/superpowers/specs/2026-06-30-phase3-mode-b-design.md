# Phase 3 — Mode B: text → scaffold → canvas (design)

Date: 2026-06-30
Status: approved, pre-implementation

## Goal

Add **Mode B** (plan.md §4): a text prompt produces a rough anime **scaffold**
that lands on the existing Phase 2 collaborative canvas as an ordered
`StrokeSet`, which the human then edits/finishes. This realises the second input
mode of the project thesis — both modes converge on one coordinate canvas.

**Key architectural insight:** Mode A is already `extract_lineart →
optimize_strokes → StrokeSet → canvas` (Phases 1–2, built + tested). Mode B's
only genuinely new compute is **text → image**. Everything downstream is reuse.
So Phase 3 = prepend one `text → image` stage and wire it through the existing
job runner, canvas, and CLI patterns.

Live AI-assist / stroke completion is **Phase 4** and out of scope here.

## Decisions (locked during brainstorming)

- **Scaffold method:** diffusion → reuse Mode A. `text → anime diffusion image →
  extract_lineart → optimize_strokes → StrokeSet`. Not pure-stroke (CLIPasso/
  DiffSketcher: abstract output, heavy dep, slow without Tensor cores). Not the
  hybrid CLIP+L2 path (more new optimizer code). Rough scaffold is acceptable —
  the human edits it on the Phase 2 canvas.
- **Compute model:** a `text2img` backend abstraction mirroring `senga/lineart/`.
  A real `diffusers` SD 1.5 anime backend runs on GPU (Kaggle/Colab notebook 03);
  a no-download `fallback` runs locally/CI in seconds so the seam is testable
  without CUDA. Not local-CPU-SD-only (minutes/image, multi-GB). Not a cloud
  inference API (network + key + external dep, against the local-first grain).
- **Surface:** web prompt input + CLI + notebook. A `/draw_text` endpoint feeds
  the SAME background job → WebSocket → canvas; `run_mode_b.py` is the headless
  path the notebook calls; notebook 03 does real GPU generation.

## Architecture

```
browser                          FastAPI server (senga/web/)
┌───────────────────────────┐    ┌────────────────────────────────────────┐
│ index.html                │ POST /draw_text (prompt + params)            │
│  • prompt box + Generate  │ ───────────────▶ jobs.py: start_text()       │
│  • (existing) image pick  │ POST /draw (image)  → jobs.py: start()        │
│  • replay + human edit    │ WS /ws/{job}    bg thread:                    │
│  • export SVG/PNG         │ ◀────────────── [text2img.generate] (Mode B)  │
└───────────────────────────┘  status/progress  → extract_lineart          │
                                /strokes/error   → optimize_strokes         │
                                                 → strokeset_to_json        │
                                          └────────────────────────────────┘

NEW: senga/text2img/   (the only new compute; mirror of senga/lineart/)
```

### New unit — `senga/text2img/`

Shaped exactly like `senga/lineart/` (path/array contract, `backend=` switch,
graceful fallback with a warning — never raises into the pipeline).

- `__init__.py` — exposes
  `generate(prompt: str, *, size: int, backend: str, device: str, seed: int,
  negative_prompt: str | None = None) -> np.ndarray` returning an RGB image,
  shape `(size, size, 3)`, float32 in `[0, 1]`.
- `generate.py` — dispatcher: `"diffusers" | "fallback"`. On an unavailable/
  failing real backend it warns and falls back (like `lineart/extract.py`).
- `diffusers_sd.py` — the real backend. diffusers `StableDiffusionPipeline`, an
  SD 1.5 anime checkpoint (id from config). `torch.float16` on CUDA / `float32`
  on CPU. Heavy `torch`/`diffusers` import is **lazy** (inside this module), so
  `fallback` and the rest of the app never pay for it.

**`fallback` behavior:** render the prompt **text onto a white canvas** with PIL
(deterministic for a fixed seed). Not art — it gives `extract_lineart` real edges
to trace so the whole seam runs end-to-end offline in seconds, and the demo
visibly reacts to the prompt with no GPU. It is a test/offline aid, **not** an
art generator.

**`diffusers` behavior:** `prompt`, `negative_prompt` (anime boilerplate default:
lowres/bad-hands/etc.), `steps`, `guidance`, `seed`, `size`. SDXL (NoobAI /
Illustrious) is a **notebook-only** swap — same backend, different `model_id`,
not wired as the default (too big for the 4–6GB local GPU).

### Config — `senga/config.py`

Add a `Text2ImgConfig` dataclass and hang it on `PipelineConfig`:

```python
@dataclass
class Text2ImgConfig:
    backend: str = "fallback"                  # "diffusers" | "fallback"
    model_id: str = "Linaqruf/anything-v3.0"   # SD 1.5 anime, diffusers format; overridable
    negative_prompt: str = ("lowres, worst quality, low quality, bad anatomy, "
                            "bad hands, text, error, signature, watermark")
    steps: int = 28
    guidance: float = 7.0
    seed: int = 0
```

`model_id` is the default SD 1.5 anime checkpoint; the notebook can override it
with an SDXL id (NoobAI / Illustrious) without code changes.

## Integration

### `senga/web/jobs.py` — generation inside the background job

Generation is slow (real diffusion = seconds–minutes), so it runs **in the
worker thread**, not the endpoint; progress streams.

- Factor the shared tail of the current `_run` (extract → optimize → emit
  strokes, with its try/except/finally) into one helper so there is a single
  copy.
- Add `JobManager.start_text(prompt, params) -> Job` beside `start(image_path,
  params)`. Both build a `Job` under the same single-job lock and spawn a worker.
- New worker `_run_text`: emit `{"type": "status", "stage": "generating"}` →
  `generate(prompt, …)` → write a temp image → call the shared tail. The temp
  image is cleaned up exactly as `_run` cleans up the upload today (best-effort
  `os.unlink` in `finally`).
- Unchanged: single-job lock, `None` sentinel, `progress`/`strokes`/`error`
  message shapes. The canvas renders the Mode B result with zero changes — it is
  the same `StrokeSet`.

### `senga/web/app.py` — `POST /draw_text`

- Form fields: `prompt` (str) + `strokes`, `iters`, `canvas`, `backend`,
  `anilines_mode` (the line-art backend, same as `/draw`) + optional `seed` and
  `t2i_backend` (`"fallback"` default | `"diffusers"`). No file upload.
- Returns `{"job_id"}`; `503` if busy. WebSocket `/ws/{job_id}` is unchanged.
- The new `status` message is additive — clients ignore unknown `type`s.

### Web UI — `index.html` / `canvas.js`

- A prompt `<input>` + **Generate** button next to the existing image picker.
- Generate → `POST /draw_text` → subscribe to the same `/ws/{job_id}` → same
  replay / human-edit / export. ~20 lines of JS reusing the existing WS handler;
  add one `else if (m.type === "status")` branch showing "generating…".

### CLI — `run_mode_b.py`

Mirrors `run_mode_a.py`:

```bash
python run_mode_b.py "a girl, anime line art" --backend fallback --out outputs/mode_b.mp4
# params: --strokes --iters --canvas --line-backend --seed --t2i-backend
```

`generate(prompt) → extract_lineart → optimize_strokes → render_replay`.
Headless; the notebook calls this.

### Notebook — `notebooks/03_mode_b.ipynb`

Thin, mirrors `01_mode_a_diffvg.ipynb`: clone repo, build GPU diffvg, fetch SD
weights, run `run_mode_b.py` with the real `diffusers` backend on a T4/P100,
watch the replay inline. No forked logic in cells.

## Data flow & protocol

**Text → strokes**
1. `POST /draw_text` (prompt + params) → `{job_id}`.
2. Client opens `WS /ws/{job_id}`.
3. Server streams `{type:"status", stage:"generating"}`, then
   `{type:"progress", step, loss}` during optimization.
4. On finish: `{type:"strokes", canvas, strokes:[…]}`, then close.

Identical to Mode A from step 3 on. `/draw` (image) path is unchanged.

## Error handling & edge cases

- Real backend unavailable / model load fails → dispatcher warns, uses
  `fallback` (pipeline never dies), same pattern as the line-art backend.
- Generation throws inside the job → `{type:"error", message}`, unlock, temp
  cleaned up — same as the Mode A error path.
- Empty prompt → fallback still renders a (near-blank) canvas; optimizer runs on
  whatever edges exist (seed sampling already degrades to uniform).
- Busy (`/draw` or `/draw_text` while a job runs) → `503` (no queue in v1).
- Temp generated image is deleted best-effort in the worker's `finally`.

## Testing

Mock the heavy parts, exercise the real seam (Phase 2 discipline).

- **`tests/test_text2img.py`** — `generate(prompt, backend="fallback")` returns a
  valid RGB array (right shape, `[0,1]`); deterministic for a fixed seed; the
  dispatcher falls back **with a warning** on an unavailable backend and never
  raises. The `diffusers` model is never loaded in tests.
- **`tests/test_app.py`** (extend) — `POST /draw_text` (fast-monkeypatched) →
  `job_id`; WS streams `status`(generating) → `progress` → `strokes`; busy →
  `503`.
- **`tests/test_jobs.py`** (extend) — a `start_text` test mirroring the existing
  `start` test (mock `generate` + `optimize_strokes`), asserting the generating
  `status` precedes the first `progress`.
- **CLI / notebook** — manual smoke only (no JS/notebook harness in v1), same as
  Mode A.

## Out of scope (explicit)

Live AI-assist / stroke completion (Phase 4); SDXL wired as the default; img2img
/ ControlNet conditioning; prompt history / galleries; multi-job queue; auth. The
`fallback` is a test/offline aid, not an art generator.

## New dependencies

`diffusers`, `transformers`, `accelerate`, `safetensors` (real backend; imported
lazily, needed only for `backend="diffusers"` on GPU). No new deps for the
`fallback` path (PIL + numpy already present).
