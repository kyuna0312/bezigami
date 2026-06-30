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
