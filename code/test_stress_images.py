import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stress_images as S  # noqa: E402


def _img(w=64, h=48):
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))


@pytest.mark.parametrize("cond", S.CONDITIONS)
def test_same_size_rgb_and_deterministic(cond):
    im = _img()
    a, b = S.degrade(im, cond, 7), S.degrade(im, cond, 7)
    assert a.size == im.size and a.mode == "RGB"
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(im))


def test_blur_reduces_detail():
    im = _img(); a = np.asarray(S.degrade(im, "blur", 0), float)
    assert np.abs(np.diff(a, axis=1)).mean() < 0.5 * np.abs(np.diff(np.asarray(im, float), axis=1)).mean()


def test_occlude_square_size_and_seed():
    im = _img(64, 48)
    a = np.asarray(S.degrade(im, "occlude", 3))
    grey = np.all(a == S.OCCLUDE_GREY, axis=2)
    assert grey.sum() >= 24 * 24                                  # side = 0.5 x 48
    b = np.asarray(S.degrade(im, "occlude", 4))
    assert not np.array_equal(a, b)                               # position depends on the item
    ys, xs = np.where(grey)
    assert ys.max() - ys.min() + 1 >= 24 and xs.max() - xs.min() + 1 >= 24


def test_lowlight_darker():
    im = _img(); a = np.asarray(S.degrade(im, "lowlight", 1), float)
    assert a.mean() < 0.35 * np.asarray(im, float).mean() + 3


def test_grayscale_input_and_unknown_condition():
    g = Image.fromarray(np.full((20, 30), 100, np.uint8))
    assert S.degrade(g, "blur", 0).mode == "RGB"
    with pytest.raises(ValueError):
        S.degrade(g, "fog", 0)
