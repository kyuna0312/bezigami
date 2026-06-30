# Phase 2 — Collaborative Coordinate Canvas (design)

Date: 2026-06-30
Status: approved, pre-implementation

## Goal

A realtime web canvas where the AI's ordered Mode A strokes and a human's pen
strokes live on **one shared representation** (`StrokeSet`). The user uploads an
anime image, the server runs Mode A, the strokes replay onto the canvas in
drawing order, and the human then adds / erases / tweaks strokes and exports the
combined result.

This realises the project thesis (plan.md §3): a human pen stroke is the same
kind of object as an AI Bézier stroke, so both append to one coordinate canvas.

Phase 2 covers the shared canvas + human drawing. Live AI-assist / completion is
**Phase 4** and explicitly out of scope here.

## Decisions (locked during brainstorming)

- **Surface:** web app — browser `<canvas>` + Python (FastAPI) backend over
  WebSocket. Matches the long-term Django/Channels direction (plan §8); gives
  true realtime + pen input.
- **Interaction loop:** AI draws → human edits. Upload → Mode A → ordered strokes
  replay → human adds/erases/tweaks → export combined StrokeSet.
- **Job model:** in-process background task (thread) + WebSocket progress. No
  Redis/Celery in v1 (single-user local dev); swap in Celery at deploy.
- **Interchange:** a serializable `StrokeSet` (JSON) is the seam between server
  compute and the canvas — required to stream strokes over the WebSocket.

## Architecture

```
browser (static, no build step)          FastAPI server (senga/web/)
┌─────────────────────────────┐          ┌──────────────────────────────┐
│ index.html                  │  POST /draw (image)                      │
│ canvas.js                   │ ───────────────────▶ jobs.py             │
│  • replay AI strokes        │          │  bg thread: optimize_strokes  │
│  • draw/erase human strokes │  WS /ws/{job}        on_step → progress  │
│  • export SVG / PNG         │ ◀─────────────────── emit final strokes  │
└─────────────────────────────┘  {progress}/{strokes}                    │
                                          │ strokeset_io.py: StrokeSet↔JSON
                                          └──────────────────────────────┘
```

### Units (each one job, well-bounded)

1. **`senga/strokeset_io.py`** — `StrokeSet ↔ JSON`.
   - Stroke schema: `{id, source: "ai"|"human", points: [[x,y], …], width, color: [r,g,b,a]}`.
   - AI stroke = 4 cubic control points; human stroke = N-point polyline. Same
     schema → the shared-canvas thesis holds.
   - `to_json(strokeset) -> dict`: read control points / width / color out of the
     diffvg `StrokeSet` tensors into plain data. `from_json(dict) -> list[stroke]`
     for the read side (no diffvg dependency to deserialize).
   - Canvas-pixel coordinates, single `canvas` size (default 512). No
     normalization in v1.

2. **`senga/web/jobs.py`** — background job runner.
   - Wraps `optimize_strokes` in a daemon thread.
   - `on_step(step, loss)` pushes `{type:"progress", step, loss}` to a per-job
     queue (also buffered for reconnect).
   - On completion converts the `StrokeSet` via `strokeset_io.to_json` and emits
     `{type:"strokes", canvas, strokes:[…]}`; on exception emits
     `{type:"error", message}`.
   - Single-job lock: one optimization at a time.

3. **`senga/web/app.py`** — FastAPI application.
   - Serves `senga/web/static/`.
   - `POST /draw` (multipart: image + params strokes/iters/canvas/backend/
     anilines_mode) → saves image, starts job, returns `{job_id}`. Returns `503`
     if a job is already running, `400` on a non-image upload.
   - `WebSocket /ws/{job_id}` → streams buffered + live progress, then the final
     strokes (or error), then closes.

4. **`senga/web/static/`** — `index.html`, `canvas.js`, `style.css`.
   - All replay / human-draw / erase / undo / export is **client-side**; the
     server only optimizes.

5. **`run_web.py`** — uvicorn entry point.

## Data flow & protocol

**Draw → strokes**
1. `POST /draw` → `{job_id}`.
2. Client opens `WS /ws/{job_id}`.
3. Server streams `{type:"progress", step, loss}`.
4. On finish: `{type:"strokes", canvas:512, strokes:[…]}`, then close.

**Client-side (no round-trips after strokes arrive)**
- **Replay**: animate AI strokes in order — play / step / scrub slider, on `<canvas>`.
- **Human draw**: pointer events → polyline → push `{source:"human"}` stroke into
  the same in-memory list. Fixed width + colour picker (no pressure in v1).
- **Erase / undo**: eraser removes strokes whose path intersects the cursor;
  `Ctrl-Z` pops the last human stroke. AI strokes are erasable too (one list).
- **Export**: SVG (one `<path>` per stroke — true vector) + PNG (canvas snapshot),
  both client-side.

## Error handling & edge cases

- Optimizer throws → `{type:"error", message}`, unlock, client shows it. (Line-art
  backend already degrades to cv2 fallback on its own.)
- WS drops mid-job → job keeps running; reconnect to `/ws/{job_id}` replays the
  buffered progress log. Result cached by id until the next `/draw`.
- Second `/draw` while busy → `503` (no queue in v1).
- Non-image upload → `400`.
- Blank target → optimizer still runs (seed sampling already falls back to uniform).

## Testing

- **`strokeset_io` round-trip** (core seam): build a small `StrokeSet` → `to_json`
  → assert schema, shapes, values stable.
- **`jobs.py` with a stubbed optimizer** (tiny iters / monkeypatch): assert
  progress callbacks fire and final JSON is well-formed. No real diffvg in tests.
- **`app.py` via FastAPI `TestClient`**: `POST /draw` returns a job_id; WS yields
  progress then strokes (stubbed job).
- **`canvas.js`**: manual smoke only — no JS test harness in v1.

## Out of scope (explicit)

Live AI-assist / completion (Phase 4); Celery/Redis + multi-user queue (deploy,
plan §8); pen pressure; mobile/touch polish; server-side mp4 export (would later
reuse `senga.replay.render_replay`); auth.

## New dependencies

`fastapi`, `uvicorn[standard]`, `python-multipart` (form uploads), `websockets`.
