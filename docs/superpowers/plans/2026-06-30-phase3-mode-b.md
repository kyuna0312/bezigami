# Phase 3 — Mode B (text → scaffold → canvas) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Mode B — a text prompt generates a rough anime image that flows through the existing Mode A pipeline (line extract → diffvg strokes → StrokeSet) onto the Phase 2 collaborative canvas.

**Architecture:** One new package `senga/text2img/` (shaped exactly like `senga/lineart/`) prepends `text → image` to the already-built `extract_lineart → optimize_strokes → StrokeSet → canvas` chain. A no-download `fallback` backend (prompt text → canvas) makes the whole seam testable offline; a lazy `diffusers` backend does real anime generation on GPU. Wired through a new `/draw_text` endpoint reusing the existing background job + WebSocket, a `run_mode_b.py` CLI, and notebook 03.

**Tech Stack:** Python 3.12, numpy, Pillow, diffusers/transformers (lazy, GPU only), FastAPI, diffvg (downstream, already built).

## Global Constraints

- Run Python as `.venv/bin/python`. No `pip` — deps via `uv pip install --python .venv/bin/python`.
- `torch.load(..., weights_only=True)` for any weight loading.
- Commits MUST NOT contain Co-Authored-By / "Generated with" / 🤖 trailers. Plain messages only.
- `generate(prompt, *, size, backend, device, seed, negative_prompt=None) -> np.ndarray` returns RGB shape `(size, size, 3)`, float32 in `[0, 1]`.
- Stroke JSON schema unchanged: `{id, source:"ai"|"human", points, width, color:[r,g,b,a]}`. WS message types: `status` `{type,stage}`, `progress` `{type,step,loss}`, `strokes` `{type,canvas,strokes}`, `error` `{type,message}`.
- Graceful-degrade rule (mirror `lineart/extract.py`): a neural backend that can't run warns and falls back to `fallback`; it never raises into the pipeline.
- `fallback` is a test/offline aid, not an art generator. The heavy `diffusers`/`torch` import stays lazy (inside `diffusers_sd.py` only).
- One job at a time; `503` when busy; `None` queue sentinel.

---

### Task 1: `senga/text2img/` module + config

**Files:**
- Create: `senga/text2img/__init__.py`, `senga/text2img/generate.py`, `senga/text2img/diffusers_sd.py`
- Modify: `senga/config.py` (add `Text2ImgConfig`, hang on `PipelineConfig`)
- Test: `tests/test_text2img.py`

**Interfaces:**
- Consumes: nothing (leaf module). numpy, Pillow (already present).
- Produces:
  - `generate(prompt: str, *, size: int = 512, backend: str = "fallback", device: str = "cpu", seed: int = 0, negative_prompt: str | None = None) -> np.ndarray` — RGB `(size, size, 3)` float32 `[0,1]`. Exported from `senga.text2img`.
  - `senga.config.Text2ImgConfig` dataclass; `DEFAULT.text2img` instance.

- [ ] **Step 1: Write the failing test**

Create `tests/test_text2img.py`:

```python
import warnings
import numpy as np

from senga.text2img import generate


def test_fallback_shape_and_range():
    img = generate("a girl, anime line art", size=64, backend="fallback")
    assert img.shape == (64, 64, 3)
    assert img.dtype == np.float32
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_fallback_is_deterministic():
    a = generate("same prompt", size=48, backend="fallback", seed=0)
    b = generate("same prompt", size=48, backend="fallback", seed=0)
    assert np.array_equal(a, b)


def test_fallback_reacts_to_prompt():
    a = generate("alpha", size=64, backend="fallback")
    b = generate("totally different words here", size=64, backend="fallback")
    assert not np.array_equal(a, b)  # text content changes the canvas


def test_unknown_backend_warns_and_falls_back():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        img = generate("x", size=32, backend="nope")
    assert img.shape == (32, 32, 3)
    assert any("nope" in str(x.message) for x in w)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_text2img.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'senga.text2img'`.

- [ ] **Step 3: Write the dispatcher + fallback**

Create `senga/text2img/generate.py`:

```python
"""Turn a text prompt into an RGB image for the Mode A pipeline to trace.

Backends, selected by `backend`:
  - "diffusers" -> real SD 1.5 anime generation (senga/text2img/diffusers_sd.py)
  - "fallback"  -> render the prompt text onto a white canvas (no download)

The diffusers backend needs a model download + GPU to be useful. If it can't
run (no diffusers/torch, model load error), we warn and fall back to the text
canvas so the pipeline still runs. The fallback is a test/offline aid, not an
art generator.

All backends return an RGB (size, size, 3) float32 array in [0,1].
"""

from __future__ import annotations

import warnings

import numpy as np


def _text_canvas(prompt: str, size: int) -> np.ndarray:
    """Deterministic placeholder: wrap the prompt as text inside a framed box.

    Gives extract_lineart real edges to trace, and makes the offline demo react
    to the prompt with no GPU. Same (prompt, size) -> identical array.
    """
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)

    # word-wrap to ~22 chars/line
    lines, cur = [], ""
    for word in prompt.split():
        if len(cur) + len(word) + 1 > 22:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    if cur:
        lines.append(cur)

    y = size // 4
    for line in lines:
        d.text((size // 12, y), line, fill=(20, 20, 20))
        y += max(10, size // 12)

    # a frame so the line extractor always has strong edges
    d.rectangle([size // 8, size // 8, size * 7 // 8, size * 7 // 8],
                outline=(0, 0, 0), width=max(1, size // 256))
    return np.asarray(img, dtype=np.float32) / 255.0


def generate(prompt: str, *, size: int = 512, backend: str = "fallback",
             device: str = "cpu", seed: int = 0,
             negative_prompt: str | None = None) -> np.ndarray:
    """Generate an RGB (size, size, 3) float32 image in [0,1] from a prompt.

    A real backend that can't run degrades to the text-canvas fallback, with a
    warning naming the reason.
    """
    if backend == "fallback":
        return _text_canvas(prompt, size)

    try:
        if backend == "diffusers":
            from . import diffusers_sd
            return diffusers_sd.generate(prompt, size=size, device=device,
                                         seed=seed, negative_prompt=negative_prompt)
        raise ValueError(f"unknown text2img backend: {backend!r}")
    except Exception as e:  # noqa: BLE001 — generation must not kill the pipeline
        warnings.warn(f"text2img backend {backend!r} failed "
                      f"({type(e).__name__}: {e}). Falling back to text canvas.")
        return _text_canvas(prompt, size)
```

- [ ] **Step 4: Write the real backend (lazy heavy import)**

Create `senga/text2img/diffusers_sd.py`:

```python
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
```

- [ ] **Step 5: Create the package init**

Create `senga/text2img/__init__.py`:

```python
"""Text -> image generation: prompt -> RGB image for the Mode A pipeline.

Backends behind `generate` (interchangeable, like senga.lineart):
  - diffusers : real SD 1.5 anime generation (GPU; lazy import)
  - fallback  : prompt text rendered on a canvas (no download; offline/CI)
"""

from .generate import generate

__all__ = ["generate"]
```

- [ ] **Step 6: Add `Text2ImgConfig` to `senga/config.py`**

In `senga/config.py`, add this dataclass immediately before `class PipelineConfig`:

```python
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
```

Then add a field to `class PipelineConfig` (after the existing `optim`/`replay` fields, before `line_backend`):

```python
    text2img: Text2ImgConfig = field(default_factory=Text2ImgConfig)
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_text2img.py -v`
Expected: 4 passed.

Also confirm config wiring:
Run: `.venv/bin/python -c "from senga.config import DEFAULT; print(DEFAULT.text2img.backend, DEFAULT.text2img.model_id)"`
Expected: `fallback Linaqruf/anything-v3.0`

- [ ] **Step 8: Commit**

```bash
git add senga/text2img/ senga/config.py tests/test_text2img.py
git commit -m "Add text2img module (fallback + diffusers) for Mode B"
```

---

### Task 2: `run_mode_b.py` — headless Mode B CLI

**Files:**
- Create: `run_mode_b.py`
- Test: none automated (mirrors `run_mode_a.py`); a manual smoke step instead.

**Interfaces:**
- Consumes: `senga.text2img.generate`; `senga.lineart.extract_lineart`; `senga.core.optimize_strokes`; `senga.replay.render_replay`; `senga.config.DEFAULT`.
- Produces: a CLI `python run_mode_b.py "<prompt>" [--out --strokes --iters --canvas --line-backend --t2i-backend --seed]`.

- [ ] **Step 1: Write `run_mode_b.py`**

Create `run_mode_b.py`:

```python
#!/usr/bin/env python3
"""Mode B entrypoint: text -> image -> line art -> diffvg strokes -> replay.

Usage:
    python run_mode_b.py "a girl, anime line art"
    python run_mode_b.py "a cat" --t2i-backend fallback --strokes 120 --iters 80 --canvas 384

Reuses the Mode A pipeline; only the first step (text -> image) is new. The
'fallback' t2i backend needs no model download (offline). Real anime generation
needs the 'diffusers' backend + a GPU (see notebooks/03_mode_b.ipynb).
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from senga.config import DEFAULT, OUTPUT_DIR
from senga.text2img import generate
from senga.lineart import extract_lineart
from senga.core import optimize_strokes
from senga.replay import render_replay


def main() -> None:
    ap = argparse.ArgumentParser(description="Senga Mode B — draw anime line art from text")
    ap.add_argument("prompt", type=str, help="text prompt")
    ap.add_argument("--out", type=str, default=str(OUTPUT_DIR / "mode_b_replay.mp4"))
    ap.add_argument("--strokes", type=int, default=DEFAULT.strokes.num_strokes)
    ap.add_argument("--iters", type=int, default=DEFAULT.optim.iterations)
    ap.add_argument("--canvas", type=int, default=DEFAULT.optim.canvas_size)
    ap.add_argument("--line-backend", type=str, default=DEFAULT.line_backend,
                    choices=["anime2sketch", "anilines", "fallback"])
    ap.add_argument("--anilines-mode", type=str, default=DEFAULT.anilines_mode,
                    choices=["basic", "detail"])
    ap.add_argument("--t2i-backend", type=str, default=DEFAULT.text2img.backend,
                    choices=["diffusers", "fallback"])
    ap.add_argument("--seed", type=int, default=DEFAULT.text2img.seed)
    args = ap.parse_args()

    import torch
    device = "cuda" if (DEFAULT.optim.device == "cuda" and torch.cuda.is_available()) else "cpu"

    print(f"[1/4] generating image ({args.t2i_backend}) for: {args.prompt!r} ...")
    img = generate(args.prompt, size=args.canvas, backend=args.t2i_backend,
                   device=device, seed=args.seed)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).save(tmp.name)
    tmp.close()

    print(f"[2/4] extracting line art ({args.line_backend}) ...")
    target = extract_lineart(tmp.name, size=args.canvas, backend=args.line_backend,
                             device=device, anilines_mode=args.anilines_mode)

    print(f"[3/4] optimizing {args.strokes} strokes for {args.iters} iters ...")

    def progress(step: int, loss: float) -> None:
        if step % 50 == 0:
            print(f"    step {step:4d}  loss {loss:.5f}")

    cfg = DEFAULT
    cfg.strokes.num_strokes = args.strokes
    cfg.optim.iterations = args.iters
    cfg.optim.canvas_size = args.canvas
    strokeset = optimize_strokes(target, cfg.strokes, cfg.optim, on_step=progress)

    print(f"[4/4] rendering replay -> {args.out} ...")
    out = render_replay(strokeset, args.out, cfg.replay)
    Path(tmp.name).unlink(missing_ok=True)
    print(f"done: {Path(out).resolve()}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify it parses and the arg surface is correct**

Run: `.venv/bin/python -c "import ast; ast.parse(open('run_mode_b.py').read())"`
Expected: no output (valid syntax).

Run: `.venv/bin/python run_mode_b.py --help`
Expected: usage text listing `prompt`, `--t2i-backend`, `--line-backend`, `--strokes`, `--iters`, `--canvas`, `--seed`.

- [ ] **Step 3: Manual end-to-end smoke (requires diffvg)**

Run: `.venv/bin/python run_mode_b.py "a girl, anime line art" --t2i-backend fallback --line-backend fallback --strokes 40 --iters 30 --canvas 192 --out outputs/mode_b_smoke.mp4`
Expected: prints `[1/4]`…`[4/4]`, loss decreasing, writes `outputs/mode_b_smoke.mp4`. (Skip if diffvg isn't built in this environment — it's exercised on the notebook.)

- [ ] **Step 4: Commit**

```bash
git add run_mode_b.py
git commit -m "Add run_mode_b.py headless Mode B CLI"
```

---

### Task 3: `senga/web/jobs.py` — Mode B background job

**Files:**
- Modify: `senga/web/jobs.py`
- Test: `tests/test_jobs.py` (extend)

**Interfaces:**
- Consumes: `senga.text2img.generate` (imported at module level so tests can monkeypatch `jobs_mod.generate`); the existing `extract_lineart`, `optimize_strokes`, `strokeset_to_json`.
- Produces: `JobManager.start_text(prompt: str, params: dict) -> Job`. `params` keys: `strokes, iters, canvas, backend, anilines_mode, t2i_backend, seed`. The worker emits `{"type":"status","stage":"generating"}` before any `progress`.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_jobs.py`:

```python
def test_start_text_emits_generating_then_strokes(monkeypatch):
    import numpy as np
    monkeypatch.setattr(jobs_mod, "generate",
                        lambda *a, **k: np.ones((32, 32, 3), dtype="float32"))
    monkeypatch.setattr(jobs_mod, "extract_lineart",
                        lambda *a, **k: np.ones((32, 32), dtype="float32"))

    def fake_optimize(target, scfg, ocfg, on_step=None):
        if on_step:
            on_step(0, 0.1)
        return _FakeStrokeSet()

    monkeypatch.setattr(jobs_mod, "optimize_strokes", fake_optimize)

    mgr = JobManager()
    job = mgr.start_text("a girl", {"strokes": 1, "iters": 1, "canvas": 32,
                                    "backend": "fallback", "anilines_mode": "basic",
                                    "t2i_backend": "fallback", "seed": 0})
    msgs = _drain(job)
    types = [m["type"] for m in msgs]
    assert types[0] == "status" and msgs[0]["stage"] == "generating"
    assert "progress" in types
    final = [m for m in msgs if m["type"] == "strokes"]
    assert len(final) == 1 and final[0]["canvas"] == 64  # _FakeStrokeSet.canvas_size
    assert job.done is True
```

Note: `_FakeStrokeSet` (already in `tests/test_jobs.py`) has `canvas_size = 64`; `strokeset_to_json` reports that, so the assert uses 64 regardless of the 32px generation size.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_jobs.py::test_start_text_emits_generating_then_strokes -v`
Expected: FAIL — `AttributeError: 'JobManager' object has no attribute 'start_text'`.

- [ ] **Step 3: Refactor the shared tail + add the Mode B worker**

In `senga/web/jobs.py`, add the import (after `from ..strokeset_io import strokeset_to_json`):

```python
import numpy as np
import tempfile

from ..text2img import generate
```

Replace the existing `_run` function with this shared-tail refactor plus the new worker:

```python
def _optimize_and_emit(job: Job, image_path: str, params: dict) -> None:
    """Shared Mode A/B tail: line art -> strokes -> emit. Raises on failure."""
    target = extract_lineart(
        image_path, size=params["canvas"], backend=params["backend"],
        device=_device(), anilines_mode=params["anilines_mode"],
    )
    scfg = copy.copy(DEFAULT.strokes)
    scfg.num_strokes = params["strokes"]
    ocfg = copy.copy(DEFAULT.optim)
    ocfg.iterations = params["iters"]
    ocfg.canvas_size = params["canvas"]
    ocfg.device = _device()

    def on_step(step: int, loss: float) -> None:
        job.queue.put({"type": "progress", "step": step, "loss": float(loss)})

    strokeset = optimize_strokes(target, scfg, ocfg, on_step=on_step)
    job.queue.put({"type": "strokes", **strokeset_to_json(strokeset)})


def _finish(job: Job, image_path: str | None) -> None:
    job.done = True
    job.queue.put(None)  # sentinel
    if image_path:  # one-shot temp the job owns; drop it best-effort
        try:
            os.unlink(image_path)
        except OSError:
            pass


def _write_temp_png(img: np.ndarray) -> str:
    arr = (np.clip(img, 0, 1) * 255).astype("uint8")
    from PIL import Image
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    Image.fromarray(arr).save(tmp.name)
    tmp.close()
    return tmp.name


def _run(job: Job, image_path: str, params: dict) -> None:
    try:
        _optimize_and_emit(job, image_path, params)
    except Exception as e:  # surface to the client, never crash the server
        job.queue.put({"type": "error", "message": str(e)})
    finally:
        _finish(job, image_path)


def _run_text(job: Job, prompt: str, params: dict) -> None:
    image_path = None
    try:
        job.queue.put({"type": "status", "stage": "generating"})
        img = generate(prompt, size=params["canvas"], backend=params["t2i_backend"],
                       device=_device(), seed=params["seed"],
                       negative_prompt=DEFAULT.text2img.negative_prompt)
        image_path = _write_temp_png(img)
        _optimize_and_emit(job, image_path, params)
    except Exception as e:  # surface to the client, never crash the server
        job.queue.put({"type": "error", "message": str(e)})
    finally:
        _finish(job, image_path)
```

- [ ] **Step 4: Add `start_text` to `JobManager`**

In `class JobManager`, add this method after `start`:

```python
    def start_text(self, prompt: str, params: dict) -> Job:
        with self._lock:
            if self.is_busy():
                raise BusyError("a job is already running")
            job = Job(id=uuid.uuid4().hex)
            self._jobs[job.id] = job
            self._current = job
        threading.Thread(target=_run_text, args=(job, prompt, params), daemon=True).start()
        return job
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_jobs.py -v`
Expected: 4 passed (3 existing + the new one).

- [ ] **Step 6: Commit**

```bash
git add senga/web/jobs.py tests/test_jobs.py
git commit -m "Add Mode B background job (start_text) reusing the Mode A tail"
```

---

### Task 4: `senga/web/app.py` — `POST /draw_text`

**Files:**
- Modify: `senga/web/app.py`
- Test: `tests/test_app.py` (extend)

**Interfaces:**
- Consumes: `manager.start_text` (Task 3); `BusyError`.
- Produces: `POST /draw_text` (form: `prompt`, `strokes`, `iters`, `canvas`, `backend`, `anilines_mode`, `t2i_backend`, `seed`) → `{"job_id"}` / `503`. WS unchanged.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_app.py` (the `_patch_fast` helper must also patch `generate`; update it as shown, then add the test):

Update `_patch_fast` — add this line inside it (alongside the existing `extract_lineart`/`optimize_strokes` patches):

```python
    monkeypatch.setattr(jobs_mod, "generate",
                        lambda *a, **k: np.ones((16, 16, 3), dtype="float32"))
```

New test:

```python
def test_draw_text_streams_status_then_strokes(monkeypatch):
    _patch_fast(monkeypatch)
    from senga.web.app import app
    client = TestClient(app)

    r = client.post("/draw_text",
                    data={"prompt": "a girl, line art", "strokes": 1, "iters": 1,
                          "canvas": 16, "backend": "fallback", "anilines_mode": "basic",
                          "t2i_backend": "fallback", "seed": 0})
    assert r.status_code == 200
    job_id = r.json()["job_id"]

    types = []
    with client.websocket_connect(f"/ws/{job_id}") as ws:
        while True:
            msg = ws.receive_json()
            types.append(msg["type"])
            if msg["type"] in ("strokes", "error"):
                break
    assert "status" in types and "progress" in types and "strokes" in types
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_app.py::test_draw_text_streams_status_then_strokes -v`
Expected: FAIL — 404 (route not defined) so `r.status_code == 200` fails.

- [ ] **Step 3: Add the endpoint**

In `senga/web/app.py`, add `Form` is already imported. Add this route after the `draw` function:

```python
@app.post("/draw_text")
async def draw_text(
    prompt: str = Form(...),
    strokes: int = Form(...),
    iters: int = Form(...),
    canvas: int = Form(...),
    backend: str = Form("anilines"),
    anilines_mode: str = Form("basic"),
    t2i_backend: str = Form("fallback"),
    seed: int = Form(0),
):
    params = {"strokes": strokes, "iters": iters, "canvas": canvas,
              "backend": backend, "anilines_mode": anilines_mode,
              "t2i_backend": t2i_backend, "seed": seed}
    try:
        job = manager.start_text(prompt, params)
    except BusyError:
        raise HTTPException(status_code=503, detail="a drawing job is already running")
    return {"job_id": job.id}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_app.py -v`
Expected: 4 passed (3 existing + the new one).

- [ ] **Step 5: Commit**

```bash
git add senga/web/app.py tests/test_app.py
git commit -m "Add POST /draw_text endpoint for Mode B"
```

---

### Task 5: Web UI — prompt box + Generate

**Files:**
- Modify: `senga/web/static/index.html`, `senga/web/static/canvas.js`
- Test: manual smoke (no JS harness, same as Phase 2).

**Interfaces:**
- Consumes: `POST /draw_text`; the `status` WS message.
- Produces: a prompt input + Generate button that drive Mode B onto the same canvas.

- [ ] **Step 1: Add the prompt controls to `index.html`**

In `senga/web/static/index.html`, inside `<section id="controls">`, immediately after the `<label>Image …</label>` line, add:

```html
      <label>Prompt <input type="text" id="prompt" placeholder="a girl, anime line art"></label>
      <label>Gen
        <select id="t2i-backend">
          <option value="fallback">fallback</option>
          <option value="diffusers">diffusers</option>
        </select>
      </label>
```

And immediately after the existing `<button id="draw">Draw</button>` line, add:

```html
      <button id="generate">Generate</button>
```

- [ ] **Step 2: Refactor the WS subscription into a reusable function in `canvas.js`**

In `senga/web/static/canvas.js`, replace the body of `$("draw").onclick` from the line `const proto = ...` through the closing `};` of `ws.onmessage` with a call to a new shared `subscribe(job_id)`. Concretely:

Replace this block (the tail of `$("draw").onclick`):

```javascript
  const { job_id } = await r.json();

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/${job_id}`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "progress") {
      $("status").textContent = `optimizing… step ${m.step} loss ${m.loss.toFixed(4)}`;
    } else if (m.type === "strokes") {
      setCanvasSize(m.canvas);
      strokes = m.strokes;
      revealed = 0;                 // start hidden, then play
      $("scrub").max = strokes.length;
      $("status").textContent = `done — ${strokes.length} AI strokes`;
      playReplay();
    } else if (m.type === "error") {
      $("status").textContent = "error: " + m.message;
    }
  };
};
```

with:

```javascript
  const { job_id } = await r.json();
  subscribe(job_id);
};

// --- server: subscribe to a job's stream (shared by Draw + Generate) -----
function subscribe(job_id) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/${job_id}`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "status") {
      $("status").textContent = m.stage === "generating" ? "generating image…" : m.stage;
    } else if (m.type === "progress") {
      $("status").textContent = `optimizing… step ${m.step} loss ${m.loss.toFixed(4)}`;
    } else if (m.type === "strokes") {
      setCanvasSize(m.canvas);
      strokes = m.strokes;
      revealed = 0;                 // start hidden, then play
      $("scrub").max = strokes.length;
      $("status").textContent = `done — ${strokes.length} AI strokes`;
      playReplay();
    } else if (m.type === "error") {
      $("status").textContent = "error: " + m.message;
    }
  };
}

// --- server: generate from a text prompt (Mode B) ------------------------
$("generate").onclick = async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt) { alert("type a prompt first"); return; }
  const fd = new FormData();
  fd.append("prompt", prompt);
  fd.append("strokes", $("strokes").value);
  fd.append("iters", $("iters").value);
  fd.append("canvas", $("canvas-size").value);
  fd.append("backend", $("backend").value);
  fd.append("anilines_mode", "basic");
  fd.append("t2i_backend", $("t2i-backend").value);
  fd.append("seed", "0");

  $("status").textContent = "starting…";
  const r = await fetch("/draw_text", { method: "POST", body: fd });
  if (!r.ok) { $("status").textContent = "error: " + (await r.text()); return; }
  const { job_id } = await r.json();
  subscribe(job_id);
};
```

- [ ] **Step 3: Verify the page still loads and serves the new controls**

Run:
```bash
.venv/bin/python -c "
from fastapi.testclient import TestClient
from senga.web.app import app
t = TestClient(app).get('/').text
assert 'id=\"prompt\"' in t and 'id=\"generate\"' in t and 'id=\"t2i-backend\"' in t
print('UI controls present')
"
```
Expected: `UI controls present`.

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass (no regressions).

- [ ] **Step 4: Manual smoke**

Run: `.venv/bin/python run_web.py` → open `http://127.0.0.1:8000`. Type a prompt, Gen=`fallback`, Strokes=120, Iters=80, Canvas=384, click **Generate**. Expect status `generating image…` → `optimizing… step N` → strokes replay onto the canvas, then editable. Ctrl-C to stop.

- [ ] **Step 5: Commit**

```bash
git add senga/web/static/index.html senga/web/static/canvas.js
git commit -m "Add Mode B prompt input + Generate to the canvas UI"
```

---

### Task 6: Wire-up — notebook, deps, docs

**Files:**
- Create: `notebooks/03_mode_b.ipynb`
- Modify: `requirements.txt`, `README.md`, `notebooks/README.md`

**Interfaces:**
- Consumes: everything above. Produces: a GPU notebook for real generation; documented, dependency-complete Mode B.

- [ ] **Step 1: Add Mode B deps to `requirements.txt`**

Append to `requirements.txt`:

```text

# 9. Phase 3 — Mode B text->image (diffusers backend; GPU. fallback needs none)
diffusers
transformers
accelerate
safetensors
```

- [ ] **Step 2: Create `notebooks/03_mode_b.ipynb`**

Create a thin notebook mirroring `01_mode_a_diffvg.ipynb` (clone repo → build GPU diffvg → run). Use this JSON (valid nbformat 4):

```json
{
 "cells": [
  {"cell_type": "markdown", "metadata": {}, "source": ["# Senga / Bézigami — Mode B on GPU (text → scaffold)\n", "\n", "Generate an anime image from text with diffusers (SD 1.5), then run the Mode A\n", "pipeline on it (line art → diffvg strokes → replay). Enable a GPU runtime first."]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": ["!nvidia-smi"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 1. Clone the repo"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": ["import os, sys\n", "REPO_URL = \"https://github.com/kyuna0312/bezigami\"\n", "BRANCH   = \"main\"\n", "REPO     = \"/content/bezigami\" if os.path.isdir(\"/content\") else \"/kaggle/working/bezigami\"\n", "if not os.path.isdir(REPO):\n", "    !git clone --branch $BRANCH $REPO_URL $REPO\n", "else:\n", "    !cd $REPO && git pull --ff-only\n", "os.chdir(REPO); sys.path.insert(0, REPO); print(\"repo:\", REPO)"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 2. Build diffvg (GPU) + install Mode B deps\n", "The C++/CUDA compile takes ~5–10 min. Run once per session."]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": ["import importlib.util\n", "if importlib.util.find_spec(\"pydiffvg\") is None:\n", "    !cd $REPO && DIFFVG_CUDA=1 bash scripts/build_diffvg.sh\n", "!pip install -q diffusers transformers accelerate safetensors"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 3. Run Mode B (real diffusers generation)\n", "First run downloads the SD 1.5 anime checkpoint (a few GB)."]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": ["PROMPT  = \"1girl, solo, anime line art, clean lineart, white background\"\n", "OUT     = \"outputs/mode_b.mp4\"\n", "!python run_mode_b.py \"$PROMPT\" --out \"$OUT\" \\\n", "    --t2i-backend diffusers --line-backend anilines \\\n", "    --strokes 1200 --iters 1000 --canvas 512 --seed 0"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 4. Watch the draw"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": ["import base64\n", "from IPython.display import HTML\n", "def show_video(path, width=512):\n", "    b64 = base64.b64encode(open(path, \"rb\").read()).decode()\n", "    return HTML(f'<video width={width} controls loop autoplay>'\n", "                f'<source src=\"data:video/mp4;base64,{b64}\" type=\"video/mp4\"></video>')\n", "show_video(OUT)"]}
 ],
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
 "nbformat": 4,
 "nbformat_minor": 5
}
```

Verify it is valid: `.venv/bin/python -c "import nbformat; nbformat.read('notebooks/03_mode_b.ipynb', as_version=4); print('nb ok')"`
Expected: `nb ok`.

- [ ] **Step 3: Document Mode B in `README.md`**

In `README.md`, in the `## Phase 2 — collaborative canvas (web)` section, replace the line:

```markdown
Pick an image, choose a backend (`fallback` needs no weights), click **Draw**,
```

with:

```markdown
Pick an image (Mode A) **or type a prompt and click Generate** (Mode B —
`fallback` Gen needs no download; `diffusers` Gen needs a GPU, see
`notebooks/03_mode_b.ipynb`). Choose a line backend (`fallback` needs no weights), click **Draw**,
```

And in the `## Roadmap` section, replace:

```markdown
- **Phase 2** ← here: collaborative coordinate canvas, web (`run_web.py`).
```

with:

```markdown
- **Phase 2**: collaborative coordinate canvas, web (`run_web.py`).
- **Phase 3** ← here: Mode B — text → scaffold → canvas (`run_mode_b.py`).
```

- [ ] **Step 4: Note notebook 03 in `notebooks/README.md`**

In `notebooks/README.md`, replace the line:

```markdown
- `03_mode_b_scaffold.ipynb` — (Phase 3) text → anime diffusion → line → diffvg.
```

with:

```markdown
- `03_mode_b.ipynb` ✅ — (Phase 3) text → anime diffusion (diffusers SD 1.5) →
  line → diffvg → replay. Reuses `run_mode_b.py`; first run downloads the model.
```

- [ ] **Step 5: Full suite + commit**

Run: `.venv/bin/python -m pytest tests/ -v`
Expected: all pass (test_text2img: 4, test_jobs: 4, test_app: 4, test_strokeset_io: 4 → plus Phase 2's WS reconnect test; no regressions).

```bash
git add requirements.txt notebooks/03_mode_b.ipynb README.md notebooks/README.md
git commit -m "Phase 3: Mode B notebook, deps, and docs"
```

---

## Self-Review notes

- **Spec coverage:** text2img module + fallback + diffusers (Task 1); config (Task 1); `/draw_text` (Task 4); generation-inside-job with `status` stage (Task 3); prompt UI (Task 5); `run_mode_b.py` (Task 2); notebook 03 (Task 6); tests on the seam (Tasks 1, 3, 4); deps + docs (Task 6). Covered.
- **Reuse:** zero changes to `lineart/`, `core/`, `strokeset_io.py`, `replay.py`. `jobs.py` shares one tail (`_optimize_and_emit`) between Mode A and Mode B.
- **Type consistency:** `generate(prompt, *, size, backend, device, seed, negative_prompt=None) -> np.ndarray (size,size,3) [0,1]` used identically in Task 1 (def), Task 2 (CLI), Task 3 (job). `start_text(prompt, params)` def (Task 3) matches call (Task 4). `params` keys (`strokes, iters, canvas, backend, anilines_mode, t2i_backend, seed`) consistent across Tasks 3–4. WS `status`/`progress`/`strokes`/`error` consistent across Tasks 3 (emit), 4 (test), 5 (JS consume).
- **Graceful degrade:** `generate` mirrors `extract_lineart` — unknown/failing backend warns + falls back, never raises (Task 1 test asserts it).
- **Deps where first needed:** diffusers/transformers/accelerate/safetensors consolidated in Task 6; fallback path adds none.
