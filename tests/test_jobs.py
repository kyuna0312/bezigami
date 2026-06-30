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
