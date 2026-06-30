"""Background runner for Mode A optimization, with a single-job manager.

One job at a time (single-user v1). A Job exposes a thread-safe queue of message
dicts ending in a None sentinel; the WebSocket endpoint forwards them to the
browser.
"""

from __future__ import annotations

import copy
import os
import queue
import threading
import uuid
from dataclasses import dataclass, field

import torch

import numpy as np
import tempfile

from ..config import DEFAULT
from ..lineart import extract_lineart
from ..core import optimize_strokes
from ..strokeset_io import strokeset_to_json
from ..text2img import generate


class BusyError(RuntimeError):
    """Raised when a job is already running."""


@dataclass
class Job:
    id: str
    queue: "queue.Queue" = field(default_factory=queue.Queue)
    done: bool = False


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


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

    def start_text(self, prompt: str, params: dict) -> Job:
        with self._lock:
            if self.is_busy():
                raise BusyError("a job is already running")
            job = Job(id=uuid.uuid4().hex)
            self._jobs[job.id] = job
            self._current = job
        threading.Thread(target=_run_text, args=(job, prompt, params), daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)
