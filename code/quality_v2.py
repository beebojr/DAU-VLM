"""E8 picture-quality features v2 and edits at several strengths (pre-declared, docs/E_SERIES_PREDECLARATION.md, E8).

No exact-grey feature: an occluding patch is found as a share of flat 16x16 blocks, whatever its colour.
K09's own edits (blur 2%, grey-128 square half the shorter side, gain 0.25 sd 6) come from stress_images.degrade, unchanged.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from stress_images import degrade

FEATURES = ["log_lap_var", "mean_grey", "std_grey", "sharp_per_contrast", "flat_block_share"]

# tag -> (class, kind, params); "k09" means stress_images.degrade with K09's exact settings
EDITS = {
    "clean": ("clean", "none", {}),
    "blur_1": ("blur", "blur", {"frac": 0.01}), "blur_3": ("blur", "blur", {"frac": 0.03}),
    "occ_025_rand": ("occlude", "occ", {"side": 0.25, "grey": None}), "occ_060_rand": ("occlude", "occ", {"side": 0.60, "grey": None}),
    "dark_015_10": ("lowlight", "dark", {"gain": 0.15, "sd": 10.0}), "dark_040_3": ("lowlight", "dark", {"gain": 0.40, "sd": 3.0}),
    "blur_05": ("blur", "blur", {"frac": 0.005}), "blur_2": ("blur", "k09", {"cond": "blur"}), "blur_4": ("blur", "blur", {"frac": 0.04}),
    "occ_050_128": ("occlude", "k09", {"cond": "occlude"}), "occ_050_rand": ("occlude", "occ", {"side": 0.50, "grey": None}),
    "dark_025_6": ("lowlight", "k09", {"cond": "lowlight"}),
    "dark_060_3": ("lowlight", "dark", {"gain": 0.60, "sd": 3.0}),   # K14 retake of a low-light picture (added 6 Nov 2026)
}
TRAIN_TAGS = ["clean", "blur_1", "blur_3", "occ_025_rand", "occ_060_rand", "dark_015_10", "dark_040_3"]
TEST_TAGS = ["clean", "blur_05", "blur_2", "blur_4", "occ_050_128", "occ_050_rand", "dark_025_6"]
K09_TAG = {"clean": "clean", "blur": "blur_2", "occlude": "occ_050_128", "lowlight": "dark_025_6"}
SEED_OCC, SEED_DARK = 20261104, 20261105


def edit(img, tag, item):
    cls, kind, p = EDITS[tag]
    img = img.convert("RGB")
    w, h = img.size; short = min(w, h)
    if kind == "none":
        return img
    if kind == "k09":
        return degrade(img, p["cond"], item)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=p["frac"] * short))
    if kind == "occ":
        rng = np.random.default_rng([SEED_OCC, int(item), int(p["side"] * 100)])
        side = max(1, int(round(p["side"] * short)))
        x0 = int(rng.integers(0, w - side + 1)); y0 = int(rng.integers(0, h - side + 1))
        grey = float(rng.integers(40, 216))
        a = np.array(img, dtype=np.float64)
        a[y0:y0 + side, x0:x0 + side] = grey + rng.normal(0, 3.0, size=(side, side, 1))
        return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))
    if kind == "dark":
        rng = np.random.default_rng([SEED_DARK, int(item), int(p["gain"] * 100)])
        a = np.asarray(img, dtype=np.float64) * p["gain"] + rng.normal(0, p["sd"], size=(h, w, 3))
        return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))
    raise ValueError(tag)


def features(img):
    a = np.asarray(img.convert("RGB"), dtype=np.float64)
    g = a @ np.array([0.299, 0.587, 0.114])
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    lv, gv = float(lap.var()), float(g.var())
    H, W = (g.shape[0] // 16) * 16, (g.shape[1] // 16) * 16
    blocks = g[:H, :W].reshape(H // 16, 16, W // 16, 16).std(axis=(1, 3))
    return {"log_lap_var": float(np.log(lv + 1e-6)), "mean_grey": float(g.mean()), "std_grey": float(g.std()),
            "sharp_per_contrast": float(np.log((lv + 1e-6) / (gv + 1e-6))), "flat_block_share": float((blocks < 5.0).mean())}
