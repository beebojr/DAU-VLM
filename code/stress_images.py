"""K09 image degradations (pre-declared in docs/K09_STRESS_PREDECLARATION.md, 1 Nov 2026). PIL + NumPy only.

  degrade(image, condition, item) -> a new RGB PIL image
    blur      Gaussian blur, radius = 2% of the shorter side                       ("ambiguous")
    occlude   mid-grey square, side = half the shorter side, random position      ("incomplete"), seed [20261101, item]
    lowlight  pixels x 0.25 + Gaussian noise sd 6 (0-255), clipped                ("challenging"), seed [20261102, item]
Deterministic: the same image, condition and item always give the same pixels.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

CONDITIONS = ("blur", "occlude", "lowlight")
BLUR_FRAC = 0.02
OCCLUDE_FRAC, OCCLUDE_GREY, OCCLUDE_SEED = 0.5, 128, 20261101
DARK_GAIN, DARK_NOISE_SD, DARK_SEED = 0.25, 6.0, 20261102


def degrade(image, condition, item):
    img = image.convert("RGB")
    w, h = img.size
    short = min(w, h)
    if condition == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=BLUR_FRAC * short))
    if condition == "occlude":
        side = max(1, int(round(OCCLUDE_FRAC * short)))
        rng = np.random.default_rng([OCCLUDE_SEED, int(item)])
        x0 = int(rng.integers(0, w - side + 1)); y0 = int(rng.integers(0, h - side + 1))
        a = np.array(img); a[y0:y0 + side, x0:x0 + side] = OCCLUDE_GREY
        return Image.fromarray(a)
    if condition == "lowlight":
        rng = np.random.default_rng([DARK_SEED, int(item)])
        a = np.asarray(img, dtype=np.float64) * DARK_GAIN + rng.normal(0.0, DARK_NOISE_SD, size=(h, w, 3))
        return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))
    raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")
