"""FastAPI app: upload an image, run Mode A in the background, stream strokes.

POST /draw            -> {"job_id"}; 503 if busy, 400 if not an image
WebSocket /ws/{id}    -> progress dicts, then the final strokes (or error)
Static front-end mounted at /.
"""

from __future__ import annotations

import asyncio
import os
import queue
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
        os.unlink(tmp.name)  # job never started — drop the upload now
        raise HTTPException(status_code=503, detail="a drawing job is already running")
    return {"job_id": job.id}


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


@app.websocket("/ws/{job_id}")
async def ws(websocket: WebSocket, job_id: str):
    await websocket.accept()
    job = manager.get(job_id)
    if job is None:
        await websocket.send_json({"type": "error", "message": "unknown job"})
        await websocket.close()
        return
    loop = asyncio.get_running_loop()
    while True:
        # Poll with a timeout so a reconnect to an already-drained job (its
        # sentinel consumed by the first reader) closes instead of blocking
        # the executor thread forever.
        try:
            msg = await loop.run_in_executor(None, job.queue.get, True, 1.0)
        except queue.Empty:
            if job.done:
                break
            continue
        if msg is None:  # sentinel
            break
        await websocket.send_json(msg)
        if msg["type"] in ("strokes", "error"):
            break
    await websocket.close()


if _STATIC.is_dir():
    app.mount("/", StaticFiles(directory=str(_STATIC), html=True), name="static")
