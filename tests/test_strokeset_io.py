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
