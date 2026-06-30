# Phase 2 — Collaborative Coordinate Canvas Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A realtime web canvas where the AI's ordered Mode A strokes and a human's pen strokes live on one shared `StrokeSet`, drawn/edited/exported together.

**Architecture:** A FastAPI server runs Mode A in a background thread and streams progress + the final strokes (as JSON) over a WebSocket. A static browser front-end replays the AI strokes, lets the human draw/erase strokes onto the same canvas, and exports SVG/PNG entirely client-side. The serializable `StrokeSet` (JSON) is the seam between server compute and the canvas.

**Tech Stack:** Python, FastAPI, uvicorn, PyTorch + diffvg (existing `senga` pipeline), vanilla JS `<canvas>` (no build step), pytest.

## Global Constraints

- Python 3.12; the venv has **no `pip`** — install packages with `uv pip install <pkg> --python .venv/bin/python`.
- Run Python via `.venv/bin/python` (or `source .venv/bin/activate` first). Tests run with `.venv/bin/python -m pytest`.
- Stroke JSON schema (used verbatim everywhere): `{"id": int, "source": "ai"|"human", "points": [[x, y], ...], "width": float, "color": [r, g, b, a]}` with coords in canvas pixels and color floats in `[0,1]`. A draw payload is `{"canvas": int, "strokes": [stroke, ...]}`.
- AI stroke = exactly 4 cubic Bézier control points; human stroke = N-point polyline. Same schema for both.
- Single-user v1: one optimization job at a time; a second `/draw` while busy returns HTTP 503.
- No Celery/Redis, no auth, no live AI-assist (those are later phases). Do not add them.
- Commit messages: no `Co-Authored-By` / "generated with" trailers.

---

## File Structure

- `senga/strokeset_io.py` — `StrokeSet` ↔ JSON (pure data; diffvg not needed to deserialize).
- `senga/web/__init__.py` — package marker.
- `senga/web/jobs.py` — background job runner + single-job manager.
- `senga/web/app.py` — FastAPI app: `POST /draw`, `WebSocket /ws/{job_id}`, static mount.
- `senga/web/static/index.html` — canvas page.
- `senga/web/static/canvas.js` — replay, human draw/erase/undo, export.
- `senga/web/static/style.css` — layout.
- `run_web.py` — uvicorn entry point.
- `tests/__init__.py`, `tests/test_strokeset_io.py`, `tests/test_jobs.py`, `tests/test_app.py`.
- Modify: `requirements.txt`, `README.md`, `senga/canvas/__init__.py` (point to the web canvas).

---

### Task 1: `strokeset_io` — StrokeSet ↔ JSON

**Files:**
- Create: `senga/strokeset_io.py`
- Test: `tests/test_strokeset_io.py`, `tests/__init__.py`

**Interfaces:**
- Consumes: `senga.core.strokes.StrokeSet` (dataclass with `points: list[Tensor(P,2)]`, `widths: list[Tensor scalar]`, `colors: list[Tensor(4,)]`, `canvas_size: int`). `to_json` reads only those four fields.
- Produces:
  - `strokeset_to_json(strokeset, *, source: str = "ai") -> dict` → `{"canvas": int, "strokes": list[dict]}`.
  - `strokes_from_json(data: dict) -> list[dict]` → validated list of stroke dicts; raises `ValueError` on bad schema.

- [ ] **Step 1: Install pytest**

Run: `uv pip install pytest --python .venv/bin/python`
Expected: installs pytest (and pluggy/iniconfig).

- [ ] **Step 2: Write the failing test**

Create `tests/__init__.py` (empty), then `tests/test_strokeset_io.py`:

```python
import torch
import pytest

from senga.core.strokes import StrokeSet
from senga.strokeset_io import strokeset_to_json, strokes_from_json


def _fake_strokeset():
    # to_json only reads points/widths/colors/canvas_size, so shapes can be empty.
    pts = torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    return StrokeSet(
        shapes=[], shape_groups=[],
        points=[pts],
        widths=[torch.tensor(1.5)],
        colors=[torch.tensor([0.0, 0.0, 0.0, 1.0])],
        canvas_size=512,
    )


def test_to_json_schema():
    out = strokeset_to_json(_fake_strokeset())
    assert out["canvas"] == 512
    assert len(out["strokes"]) == 1
    s = out["strokes"][0]
    assert s["id"] == 0
    assert s["source"] == "ai"
    assert s["points"] == [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert s["width"] == pytest.approx(1.5)
    assert s["color"] == pytest.approx([0.0, 0.0, 0.0, 1.0])


def test_source_override():
    out = strokeset_to_json(_fake_strokeset(), source="human")
    assert out["strokes"][0]["source"] == "human"


def test_from_json_roundtrip():
    out = strokeset_to_json(_fake_strokeset())
    strokes = strokes_from_json(out)
    assert strokes == out["strokes"]


def test_from_json_rejects_bad_schema():
    with pytest.raises(ValueError):
        strokes_from_json({"canvas": 512})  # missing "strokes"
    with pytest.raises(ValueError):
        strokes_from_json({"strokes": [{"id": 0}]})  # missing keys
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_strokeset_io.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'senga.strokeset_io'`.

- [ ] **Step 4: Write minimal implementation**

Create `senga/strokeset_io.py`:

```python
"""Serialize a StrokeSet to/from the canvas JSON interchange.

A stroke = {id, source, points, width, color}. AI strokes carry 4 cubic Bézier
control points; human strokes carry an N-point polyline. Same schema for both —
that is the shared-canvas thesis. Coordinates are canvas pixels; colors are
floats in [0,1].
"""

from __future__ import annotations

_STROKE_KEYS = {"id", "source", "points", "width", "color"}


def strokeset_to_json(strokeset, *, source: str = "ai") -> dict:
    """Convert a diffvg StrokeSet into {"canvas": int, "strokes": [...]}."""
    strokes = []
    for i, (pts, w, c) in enumerate(zip(strokeset.points, strokeset.widths, strokeset.colors)):
        strokes.append({
            "id": i,
            "source": source,
            "points": pts.detach().cpu().tolist(),
            "width": float(w.detach().cpu()),
            "color": [float(v) for v in c.detach().cpu().tolist()],
        })
    return {"canvas": int(strokeset.canvas_size), "strokes": strokes}


def strokes_from_json(data: dict) -> list[dict]:
    """Validate and return the stroke list from a draw payload."""
    if not isinstance(data, dict) or "strokes" not in data:
        raise ValueError("payload missing 'strokes'")
    strokes = data["strokes"]
    if not isinstance(strokes, list):
        raise ValueError("'strokes' must be a list")
    for s in strokes:
        if not isinstance(s, dict) or not _STROKE_KEYS.issubset(s):
            raise ValueError(f"stroke missing keys {_STROKE_KEYS}: {s}")
    return strokes
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_strokeset_io.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add senga/strokeset_io.py tests/__init__.py tests/test_strokeset_io.py
git commit -m "Add StrokeSet <-> JSON interchange for the canvas"
```

---

### Task 2: `web/jobs.py` — background job runner

**Files:**
- Create: `senga/web/__init__.py` (empty), `senga/web/jobs.py`
- Test: `tests/test_jobs.py`

**Interfaces:**
- Consumes: `senga.lineart.extract_lineart`, `senga.core.optimize_strokes`, `senga.config.DEFAULT`, `senga.strokeset_io.strokeset_to_json`. Tests monkeypatch `senga.web.jobs.extract_lineart` and `senga.web.jobs.optimize_strokes`.
- Produces:
  - `class JobManager` with `is_busy() -> bool`, `start(image_path: str, params: dict) -> Job` (raises `BusyError` if a job is running), `get(job_id: str) -> Job | None`.
  - `class Job` with `id: str`, `queue: queue.Queue` (yields message dicts then a `None` sentinel), `done: bool`.
  - `class BusyError(RuntimeError)`.
  - `params` keys: `strokes:int, iters:int, canvas:int, backend:str, anilines_mode:str`.
  - Message dicts: `{"type":"progress","step":int,"loss":float}`, `{"type":"strokes","canvas":int,"strokes":[...]}`, `{"type":"error","message":str}`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_jobs.py`:

```python
import time
import numpy as np
import pytest

from senga.web import jobs as jobs_mod
from senga.web.jobs import JobManager, BusyError


class _FakeStrokeSet:
    def __init__(self):
        import torch
        self.points = [torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])]
        self.widths = [torch.tensor(1.0)]
        self.colors = [torch.tensor([0.0, 0.0, 0.0, 1.0])]
        self.canvas_size = 64


def _drain(job, timeout=5.0):
    msgs = []
    end = time.time() + timeout
    while time.time() < end:
        m = job.queue.get(timeout=timeout)
        if m is None:
            break
        msgs.append(m)
    return msgs


def test_job_runs_and_emits_progress_then_strokes(monkeypatch):
    monkeypatch.setattr(jobs_mod, "extract_lineart",
                        lambda *a, **k: np.ones((64, 64), dtype="float32"))

    def fake_optimize(target, scfg, ocfg, on_step=None):
        for step in range(3):
            if on_step:
                on_step(step, 0.1 - step * 0.01)
        return _FakeStrokeSet()

    monkeypatch.setattr(jobs_mod, "optimize_strokes", fake_optimize)

    mgr = JobManager()
    job = mgr.start("ignored.png", {"strokes": 1, "iters": 3, "canvas": 64,
                                    "backend": "fallback", "anilines_mode": "basic"})
    msgs = _drain(job)
    assert [m["type"] for m in msgs if m["type"] == "progress"].count("progress") == 3
    final = [m for m in msgs if m["type"] == "strokes"]
    assert len(final) == 1
    assert final[0]["canvas"] == 64 and len(final[0]["strokes"]) == 1
    assert job.done is True


def test_busy_rejects_second_job(monkeypatch):
    monkeypatch.setattr(jobs_mod, "extract_lineart",
                        lambda *a, **k: np.ones((8, 8), dtype="float32"))

    def slow_optimize(target, scfg, ocfg, on_step=None):
        time.sleep(0.3)
        return _FakeStrokeSet()

    monkeypatch.setattr(jobs_mod, "optimize_strokes", slow_optimize)
    mgr = JobManager()
    mgr.start("a.png", {"strokes": 1, "iters": 1, "canvas": 8,
                        "backend": "fallback", "anilines_mode": "basic"})
    with pytest.raises(BusyError):
        mgr.start("b.png", {"strokes": 1, "iters": 1, "canvas": 8,
                            "backend": "fallback", "anilines_mode": "basic"})


def test_error_is_emitted(monkeypatch):
    monkeypatch.setattr(jobs_mod, "extract_lineart",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    mgr = JobManager()
    job = mgr.start("a.png", {"strokes": 1, "iters": 1, "canvas": 8,
                              "backend": "fallback", "anilines_mode": "basic"})
    msgs = _drain(job)
    assert any(m["type"] == "error" and "boom" in m["message"] for m in msgs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_jobs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'senga.web'`.

- [ ] **Step 3: Write minimal implementation**

Create `senga/web/__init__.py` (empty). Create `senga/web/jobs.py`:

```python
"""Background runner for Mode A optimization, with a single-job manager.

One job at a time (single-user v1). A Job exposes a thread-safe queue of message
dicts ending in a None sentinel; the WebSocket endpoint forwards them to the
browser.
"""

from __future__ import annotations

import queue
import threading
import uuid
from dataclasses import dataclass, field

import torch

from ..config import DEFAULT
from ..lineart import extract_lineart
from ..core import optimize_strokes
from ..strokeset_io import strokeset_to_json


class BusyError(RuntimeError):
    """Raised when a job is already running."""


@dataclass
class Job:
    id: str
    queue: "queue.Queue" = field(default_factory=queue.Queue)
    done: bool = False


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _run(job: Job, image_path: str, params: dict) -> None:
    try:
        target = extract_lineart(
            image_path, size=params["canvas"], backend=params["backend"],
            device=_device(), anilines_mode=params["anilines_mode"],
        )
        scfg = DEFAULT.strokes
        scfg.num_strokes = params["strokes"]
        ocfg = DEFAULT.optim
        ocfg.iterations = params["iters"]
        ocfg.canvas_size = params["canvas"]
        ocfg.device = _device()

        def on_step(step: int, loss: float) -> None:
            job.queue.put({"type": "progress", "step": step, "loss": float(loss)})

        strokeset = optimize_strokes(target, scfg, ocfg, on_step=on_step)
        job.queue.put({"type": "strokes", **strokeset_to_json(strokeset)})
    except Exception as e:  # surface to the client, never crash the server
        job.queue.put({"type": "error", "message": str(e)})
    finally:
        job.done = True
        job.queue.put(None)  # sentinel


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._current: Job | None = None

    def is_busy(self) -> bool:
        return self._current is not None and not self._current.done

    def start(self, image_path: str, params: dict) -> Job:
        with self._lock:
            if self.is_busy():
                raise BusyError("a job is already running")
            job = Job(id=uuid.uuid4().hex)
            self._jobs[job.id] = job
            self._current = job
        threading.Thread(target=_run, args=(job, image_path, params), daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_jobs.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add senga/web/__init__.py senga/web/jobs.py tests/test_jobs.py
git commit -m "Add background Mode A job runner + single-job manager"
```

---

### Task 3: `web/app.py` — FastAPI endpoints

**Files:**
- Create: `senga/web/app.py`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `senga.web.jobs.JobManager`, `BusyError`. Tests monkeypatch `senga.web.jobs.extract_lineart` and `senga.web.jobs.optimize_strokes` (fast fakes).
- Produces:
  - `app` (FastAPI). `POST /draw` form fields: `image` (UploadFile), `strokes`, `iters`, `canvas`, `backend`, `anilines_mode`; returns `{"job_id": str}` or 503 (busy) / 400 (not an image).
  - `WebSocket /ws/{job_id}` streams the job's message dicts as JSON, then closes.
  - `manager` (module-level `JobManager`) — referenced by the WS endpoint.

- [ ] **Step 1: Install web deps**

Run: `uv pip install "fastapi" "uvicorn[standard]" python-multipart httpx --python .venv/bin/python`
Expected: installs fastapi, uvicorn, python-multipart, httpx, starlette.

- [ ] **Step 2: Write the failing test**

Create `tests/test_app.py`:

```python
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from senga.web import jobs as jobs_mod


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(buf, format="PNG")
    return buf.getvalue()


def _patch_fast(monkeypatch):
    import torch

    class _SS:
        points = [torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])]
        widths = [torch.tensor(1.0)]
        colors = [torch.tensor([0.0, 0.0, 0.0, 1.0])]
        canvas_size = 16

    monkeypatch.setattr(jobs_mod, "extract_lineart",
                        lambda *a, **k: np.ones((16, 16), dtype="float32"))

    def fake_optimize(target, scfg, ocfg, on_step=None):
        if on_step:
            on_step(0, 0.1)
        return _SS()

    monkeypatch.setattr(jobs_mod, "optimize_strokes", fake_optimize)


def test_draw_then_ws_streams_strokes(monkeypatch):
    _patch_fast(monkeypatch)
    from senga.web.app import app
    client = TestClient(app)

    r = client.post("/draw",
                    files={"image": ("a.png", _png_bytes(), "image/png")},
                    data={"strokes": 1, "iters": 1, "canvas": 16,
                          "backend": "fallback", "anilines_mode": "basic"})
    assert r.status_code == 200
    job_id = r.json()["job_id"]

    types = []
    with client.websocket_connect(f"/ws/{job_id}") as ws:
        while True:
            msg = ws.receive_json()
            types.append(msg["type"])
            if msg["type"] in ("strokes", "error"):
                break
    assert "progress" in types and "strokes" in types


def test_draw_rejects_non_image(monkeypatch):
    _patch_fast(monkeypatch)
    from senga.web.app import app
    client = TestClient(app)
    r = client.post("/draw",
                    files={"image": ("a.txt", b"not an image", "text/plain")},
                    data={"strokes": 1, "iters": 1, "canvas": 16,
                          "backend": "fallback", "anilines_mode": "basic"})
    assert r.status_code == 400
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_app.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'senga.web.app'`.

- [ ] **Step 4: Write minimal implementation**

Create `senga/web/app.py`:

```python
"""FastAPI app: upload an image, run Mode A in the background, stream strokes.

POST /draw            -> {"job_id"}; 503 if busy, 400 if not an image
WebSocket /ws/{id}    -> progress dicts, then the final strokes (or error)
Static front-end mounted at /.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, WebSocket
from fastapi.staticfiles import StaticFiles

from .jobs import JobManager, BusyError

app = FastAPI(title="Senga — collaborative canvas")
manager = JobManager()

_STATIC = Path(__file__).parent / "static"


@app.post("/draw")
async def draw(
    image: UploadFile = File(...),
    strokes: int = Form(...),
    iters: int = Form(...),
    canvas: int = Form(...),
    backend: str = Form("anilines"),
    anilines_mode: str = Form("basic"),
):
    if not (image.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="upload must be an image")
    suffix = Path(image.filename or "upload.png").suffix or ".png"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(await image.read())
    tmp.close()
    params = {"strokes": strokes, "iters": iters, "canvas": canvas,
              "backend": backend, "anilines_mode": anilines_mode}
    try:
        job = manager.start(tmp.name, params)
    except BusyError:
        raise HTTPException(status_code=503, detail="a drawing job is already running")
    return {"job_id": job.id}


@app.websocket("/ws/{job_id}")
async def ws(websocket: WebSocket, job_id: str):
    await websocket.accept()
    job = manager.get(job_id)
    if job is None:
        await websocket.send_json({"type": "error", "message": "unknown job"})
        await websocket.close()
        return
    loop = asyncio.get_event_loop()
    while True:
        msg = await loop.run_in_executor(None, job.queue.get)
        if msg is None:  # sentinel
            break
        await websocket.send_json(msg)
        if msg["type"] in ("strokes", "error"):
            break
    await websocket.close()


if _STATIC.is_dir():
    app.mount("/", StaticFiles(directory=str(_STATIC), html=True), name="static")
```

- [ ] **Step 5: Create the static dir so the mount succeeds**

Run: `mkdir -p senga/web/static && touch senga/web/static/.gitkeep`
(The real front-end lands in Task 4; the mount guards on the dir existing.)

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_app.py -v`
Expected: 2 passed.

- [ ] **Step 7: Commit**

```bash
git add senga/web/app.py tests/test_app.py senga/web/static/.gitkeep
git commit -m "Add FastAPI /draw + WebSocket streaming endpoints"
```

---

### Task 4: Front-end — canvas page + drawing/replay/export

**Files:**
- Create: `senga/web/static/index.html`, `senga/web/static/canvas.js`, `senga/web/static/style.css`
- Create: `run_web.py`

**Interfaces:**
- Consumes: `POST /draw`, `WebSocket /ws/{job_id}`, stroke JSON schema (Global Constraints).
- Produces: a working browser canvas (manual smoke — no JS test harness in v1) and `run_web.py` (uvicorn entry).

- [ ] **Step 1: Write `senga/web/static/index.html`**

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Senga — collaborative canvas</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <header>
    <strong>Senga</strong> — AI draws, you finish.
  </header>
  <main>
    <section id="controls">
      <label>Image <input type="file" id="image" accept="image/*"></label>
      <label>Strokes <input type="number" id="strokes" value="200" min="10" max="3000"></label>
      <label>Iters <input type="number" id="iters" value="200" min="10" max="3000"></label>
      <label>Canvas <input type="number" id="canvas-size" value="512" min="128" max="1024" step="64"></label>
      <label>Backend
        <select id="backend">
          <option value="anilines">anilines</option>
          <option value="anime2sketch">anime2sketch</option>
          <option value="fallback">fallback</option>
        </select>
      </label>
      <button id="draw">Draw</button>
      <span id="status">idle</span>
    </section>

    <section id="stage">
      <canvas id="canvas" width="512" height="512"></canvas>
    </section>

    <section id="tools">
      <label><input type="radio" name="tool" value="pen" checked> Pen</label>
      <label><input type="radio" name="tool" value="erase"> Erase</label>
      <label>Color <input type="color" id="color" value="#000000"></label>
      <label>Width <input type="range" id="width" min="1" max="8" value="2"></label>
      <button id="undo">Undo (human)</button>
      <input type="range" id="scrub" min="0" max="0" value="0" title="replay scrub">
      <button id="play">Play</button>
      <button id="export-svg">Export SVG</button>
      <button id="export-png">Export PNG</button>
    </section>
  </main>
  <script src="canvas.js"></script>
</body>
</html>
```

- [ ] **Step 2: Write `senga/web/static/style.css`**

```css
* { box-sizing: border-box; font-family: system-ui, sans-serif; }
body { margin: 0; background: #f4f4f5; color: #18181b; }
header { padding: 10px 16px; background: #18181b; color: #fafafa; }
main { display: flex; flex-direction: column; gap: 12px; padding: 16px; align-items: center; }
#controls, #tools { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: center; }
label { display: inline-flex; gap: 6px; align-items: center; font-size: 14px; }
input[type=number] { width: 70px; }
#stage { background: #fff; box-shadow: 0 1px 6px rgba(0,0,0,.15); }
canvas { display: block; touch-action: none; cursor: crosshair; }
button { padding: 6px 12px; border: 1px solid #d4d4d8; background: #fff; border-radius: 6px; cursor: pointer; }
button:hover { background: #f4f4f5; }
#status { font-size: 13px; color: #52525b; }
```

- [ ] **Step 3: Write `senga/web/static/canvas.js`**

```javascript
// Senga collaborative canvas: replay AI strokes, draw/erase human strokes,
// export. One stroke list holds both sources (the shared-canvas thesis).
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

let strokes = [];      // {id, source, points:[[x,y]], width, color:[r,g,b,a]}
let revealed = Infinity; // how many strokes are visible (for replay scrub)
let drawing = null;    // in-progress human stroke

const hexToRgba = (hex) => {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, 1];
};
const rgbaToCss = (c) =>
  `rgba(${Math.round(c[0]*255)},${Math.round(c[1]*255)},${Math.round(c[2]*255)},${c[3]})`;

function strokePath(s) {
  const p = new Path2D();
  const pts = s.points;
  if (!pts.length) return p;
  p.moveTo(pts[0][0], pts[0][1]);
  if (s.source === "ai" && pts.length === 4) {
    p.bezierCurveTo(pts[1][0], pts[1][1], pts[2][0], pts[2][1], pts[3][0], pts[3][1]);
  } else {
    for (let i = 1; i < pts.length; i++) p.lineTo(pts[i][0], pts[i][1]);
  }
  return p;
}

function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const limit = Math.min(revealed, strokes.length);
  for (let i = 0; i < limit; i++) {
    const s = strokes[i];
    ctx.strokeStyle = rgbaToCss(s.color);
    ctx.lineWidth = s.width;
    ctx.stroke(strokePath(s));
  }
  if (drawing) {
    ctx.strokeStyle = rgbaToCss(drawing.color);
    ctx.lineWidth = drawing.width;
    ctx.stroke(strokePath(drawing));
  }
}

function setCanvasSize(n) {
  canvas.width = n; canvas.height = n;
  $("scrub").max = strokes.length;
  render();
}

// --- server: request a drawing -------------------------------------------
$("draw").onclick = async () => {
  const file = $("image").files[0];
  if (!file) { alert("pick an image first"); return; }
  const fd = new FormData();
  fd.append("image", file);
  fd.append("strokes", $("strokes").value);
  fd.append("iters", $("iters").value);
  fd.append("canvas", $("canvas-size").value);
  fd.append("backend", $("backend").value);
  fd.append("anilines_mode", "basic");

  $("status").textContent = "starting…";
  const r = await fetch("/draw", { method: "POST", body: fd });
  if (!r.ok) { $("status").textContent = "error: " + (await r.text()); return; }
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

// --- replay --------------------------------------------------------------
function playReplay() {
  revealed = 0;
  const tick = () => {
    revealed = Math.min(revealed + 2, strokes.length);
    $("scrub").value = revealed;
    render();
    if (revealed < strokes.length) requestAnimationFrame(tick);
  };
  tick();
}
$("play").onclick = playReplay;
$("scrub").oninput = (e) => { revealed = +e.target.value; render(); };

// --- human drawing -------------------------------------------------------
const tool = () => document.querySelector('input[name=tool]:checked').value;
const pos = (e) => {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * canvas.width / r.width,
          (e.clientY - r.top) * canvas.height / r.height];
};

canvas.addEventListener("pointerdown", (e) => {
  revealed = Infinity;             // editing shows everything
  if (tool() === "erase") { eraseAt(pos(e)); return; }
  drawing = { id: -1, source: "human", points: [pos(e)],
              width: +$("width").value, color: hexToRgba($("color").value) };
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  if (tool() === "erase" && e.buttons) { eraseAt(pos(e)); return; }
  if (!drawing) return;
  drawing.points.push(pos(e));
  render();
});
canvas.addEventListener("pointerup", () => {
  if (drawing && drawing.points.length > 1) {
    drawing.id = strokes.length;
    strokes.push(drawing);
    $("scrub").max = strokes.length;
  }
  drawing = null;
  render();
});

function eraseAt([x, y]) {
  // remove the topmost stroke whose path is near the cursor
  for (let i = strokes.length - 1; i >= 0; i--) {
    ctx.lineWidth = Math.max(strokes[i].width + 6, 8);
    if (ctx.isPointInStroke(strokePath(strokes[i]), x, y)) {
      strokes.splice(i, 1);
      $("scrub").max = strokes.length;
      render();
      return;
    }
  }
}

$("undo").onclick = () => {
  for (let i = strokes.length - 1; i >= 0; i--) {
    if (strokes[i].source === "human") { strokes.splice(i, 1); break; }
  }
  $("scrub").max = strokes.length;
  render();
};

// --- export --------------------------------------------------------------
$("export-png").onclick = () => {
  revealed = Infinity; render();
  const a = document.createElement("a");
  a.download = "senga.png";
  a.href = canvas.toDataURL("image/png");
  a.click();
};

$("export-svg").onclick = () => {
  const n = canvas.width;
  const paths = strokes.map((s) => {
    const pts = s.points;
    let d = `M ${pts[0][0]} ${pts[0][1]}`;
    if (s.source === "ai" && pts.length === 4) {
      d += ` C ${pts[1][0]} ${pts[1][1]} ${pts[2][0]} ${pts[2][1]} ${pts[3][0]} ${pts[3][1]}`;
    } else {
      for (let i = 1; i < pts.length; i++) d += ` L ${pts[i][0]} ${pts[i][1]}`;
    }
    const col = rgbaToCss(s.color);
    return `<path d="${d}" fill="none" stroke="${col}" stroke-width="${s.width}" stroke-linecap="round"/>`;
  }).join("\n");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${n}" height="${n}" viewBox="0 0 ${n} ${n}">\n<rect width="${n}" height="${n}" fill="white"/>\n${paths}\n</svg>`;
  const a = document.createElement("a");
  a.download = "senga.svg";
  a.href = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  a.click();
};

render();
```

- [ ] **Step 4: Write `run_web.py`**

```python
#!/usr/bin/env python3
"""Launch the Senga collaborative canvas web app.

    python run_web.py            # http://127.0.0.1:8000
    python run_web.py --port 9000

Requires diffvg + the line-art weights for real runs (see README); the
'fallback' backend works with no weights.
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()
    uvicorn.run("senga.web.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Manual smoke test**

Run: `.venv/bin/python run_web.py` then open `http://127.0.0.1:8000`.
Do: pick an anime image, set Backend=`fallback` (no weights needed), Strokes=120, Iters=80, Canvas=384, click **Draw**.
Expected: status shows `optimizing… step N`, then the strokes replay onto the canvas. Then: draw with the pen (a new stroke appears), Erase removes a stroke, Undo removes your last pen stroke, Export SVG/PNG download files. Stop the server with Ctrl-C.

- [ ] **Step 6: Commit**

```bash
git add senga/web/static/index.html senga/web/static/canvas.js senga/web/static/style.css run_web.py
git commit -m "Add collaborative canvas front-end + web entry point"
```

---

### Task 5: Wire-up — deps, docs, package pointer, full test run

**Files:**
- Modify: `requirements.txt`, `README.md`, `senga/canvas/__init__.py`

**Interfaces:**
- Consumes: everything above. Produces: documented, dependency-complete feature; green test suite.

- [ ] **Step 1: Add web deps to `requirements.txt`**

Append to `requirements.txt`:

```text

# 8. Phase 2 — collaborative canvas web app
fastapi
uvicorn[standard]
python-multipart
# dev/test
pytest
httpx
```

- [ ] **Step 2: Point the canvas package docstring at the implementation**

Replace the body of `senga/canvas/__init__.py` with:

```python
"""Coordinate canvas — shared surface where AI strokes and human strokes live.

Phase 2 is implemented as a web app under ``senga/web`` (FastAPI + a browser
``<canvas>``): the AI's ordered Mode A strokes and the human's pen strokes share
one ``StrokeSet`` JSON (see ``senga/strokeset_io.py``). Launch it with
``python run_web.py``.

The key idea holds: a human pen stroke is the same kind of object as an AI
Bézier stroke, so both append to one stroke list.
"""
```

- [ ] **Step 3: Add a "Phase 2 — collaborative canvas" section to `README.md`**

Insert after the `## Run` section:

```markdown
## Phase 2 — collaborative canvas (web)

AI draws, you finish. A FastAPI app runs Mode A in the background and streams the
ordered strokes to a browser canvas; you then draw/erase strokes on the same
surface and export SVG/PNG.

```bash
python run_web.py            # http://127.0.0.1:8000
```

Pick an image, choose a backend (`fallback` needs no weights), click **Draw**,
watch the strokes replay, then add your own. AI strokes and human strokes share
one representation (`senga/strokeset_io.py`). Design + plan live under
`docs/superpowers/`.
```

- [ ] **Step 4: Run the full test suite**

Run: `.venv/bin/python -m pytest tests/ -v`
Expected: all tests pass (test_strokeset_io: 4, test_jobs: 3, test_app: 2).

- [ ] **Step 5: Commit**

```bash
git add requirements.txt README.md senga/canvas/__init__.py
git commit -m "Phase 2: wire web deps, docs, and canvas package pointer"
```

---

## Self-Review notes

- **Spec coverage:** surface=web (Tasks 3–4), AI→human loop (Task 4 replay + draw), in-process bg job + WS (Tasks 2–3), StrokeSet↔JSON interchange (Task 1), error/busy/400 (Tasks 2–3), tests on the three seams (Tasks 1–3), client-side export (Task 4). Out-of-scope items are not implemented. Covered.
- **Coordinate space / schema:** one schema, canvas pixels, color floats [0,1] — consistent across `strokeset_io`, `jobs`, `app`, `canvas.js`, SVG export.
- **Type consistency:** `strokeset_to_json`/`strokes_from_json`, `JobManager.start/get/is_busy`, `Job.queue` sentinel `None`, message `type`s (`progress`/`strokes`/`error`) match across tasks.
- **Deps introduced where first needed:** pytest (Task 1), fastapi/uvicorn/multipart/httpx (Task 3), consolidated into `requirements.txt` (Task 5).
