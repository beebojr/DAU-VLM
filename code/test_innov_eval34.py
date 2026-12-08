import hashlib
import json

import numpy as np

import innov_eval as E
import innov_eval3 as E3
import innov_eval4 as E4
import quality_v2 as Q


def test_frozen_file_is_the_frozen_one():
    assert hashlib.sha256(E4.FROZEN.read_bytes()).hexdigest() == E4.FROZEN_SHA


def test_frozen_formula_reproduces_d02_policy():
    fz = E4.frozen()
    clean = E.S.fit_clean(E.K06B, E.K07)
    d, Bt = clean["data"], clean["B"]
    X = np.column_stack([d.signals[k] for k in fz["signals_full"]]).astype(float)
    assert np.allclose(E3.apply_lr(fz["U"], X[Bt]), clean["U_B"], atol=1e-10)
    assert fz["t_answer"] == clean["t_answer"]


def test_e11_reader_runs_and_reproduces_d02_numbers_on_old_data():
    r = E4.e11(E.K06B, E.K07, b=200)          # pipeline check on old data, not a result
    assert r["n"] == 545 and set(r) >= {"C1", "C2", "C3", "C4", "holm"}
    assert abs(r["C2"]["error_always"] - 0.253) < 0.001


def test_wilson_interval():
    lo, hi = E4.wilson(10, 100)
    assert 0.05 < lo < 0.1 < hi < 0.18


def test_edits_are_deterministic_and_k09_identical():
    from PIL import Image
    from stress_images import degrade
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 80, 3), dtype=np.uint8))
    for tag in Q.EDITS:
        assert np.array_equal(np.asarray(Q.edit(img, tag, 7)), np.asarray(Q.edit(img, tag, 7)))
    assert np.array_equal(np.asarray(Q.edit(img, "blur_2", 7)), np.asarray(degrade(img, "blur", 7)))
    assert set(Q.TRAIN_TAGS) & set(Q.TEST_TAGS) == {"clean"}
