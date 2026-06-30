import io
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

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
    monkeypatch.setattr(jobs_mod, "generate",
                        lambda *a, **k: np.ones((16, 16, 3), dtype="float32"))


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


def test_ws_reconnect_to_drained_job_closes(monkeypatch):
    # A second WS connection to a finished job (sentinel already consumed by the
    # first reader) must close promptly, not block forever on queue.get.
    _patch_fast(monkeypatch)
    from senga.web.app import app
    client = TestClient(app)

    r = client.post("/draw",
                    files={"image": ("a.png", _png_bytes(), "image/png")},
                    data={"strokes": 1, "iters": 1, "canvas": 16,
                          "backend": "fallback", "anilines_mode": "basic"})
    job_id = r.json()["job_id"]

    # first consumer drains to the terminal message
    with client.websocket_connect(f"/ws/{job_id}") as ws:
        while ws.receive_json()["type"] not in ("strokes", "error"):
            pass

    # second consumer: job is done + queue drained -> must close, not hang
    with client.websocket_connect(f"/ws/{job_id}") as ws:
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_draw_rejects_non_image(monkeypatch):
    _patch_fast(monkeypatch)
    from senga.web.app import app
    client = TestClient(app)
    r = client.post("/draw",
                    files={"image": ("a.txt", b"not an image", "text/plain")},
                    data={"strokes": 1, "iters": 1, "canvas": 16,
                          "backend": "fallback", "anilines_mode": "basic"})
    assert r.status_code == 400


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
