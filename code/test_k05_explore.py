"""CPU tests for k05_explore.py (exploratory AUROC on the K05 dev items)."""
import json
import os
from pathlib import Path

import pytest

import k05_explore as KE

ANSWERS = Path(__file__).resolve().parent.parent / "data/cache/k05/k05_answers.jsonl"


def test_auroc_perfect_inverse_and_ties():
    assert KE.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert KE.auroc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert KE.auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == 0.5


def test_auroc_single_class_is_nan():
    assert KE.auroc([0.1, 0.2], [1, 1]) != KE.auroc([0.1, 0.2], [1, 1])  # NaN


def test_auroc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    import random
    rng = random.Random(1)
    s = [rng.choice([0, 0.1, 0.2, 0.5, 1]) for _ in range(60)]
    y = [rng.randrange(2) for _ in range(60)]
    assert KE.auroc(s, y) == pytest.approx(sk.roc_auc_score(y, s))


def test_paired_ci_of_identical_signals_is_zero():
    s = [0.1, 0.4, 0.35, 0.8, 0.2, 0.9]; y = [0, 1, 0, 1, 0, 1]
    assert KE.paired_ci(s, s, y, n_boot=200) == (0.0, 0.0)


@pytest.mark.skipif(not ANSWERS.exists(), reason="K05 outputs not present")
def test_reproduces_documented_numbers():
    recs = [json.loads(l) for l in open(ANSWERS, encoding="utf-8") if l.strip()]
    res = KE.explore(recs)
    r = res["rows"]
    assert res["n_items"] == 100 and res["n_errors"] == 50
    assert round(r[KE.REFERENCE]["auroc"], 3) == 0.792
    assert round(r["greedy flip rate σ=20"]["auroc"], 3) == 0.674
    assert round(r["greedy flip rate σ=10"]["auroc"], 3) == 0.714
    assert round(r["1 - share of σ=20 samples = a0"]["auroc"], 3) == 0.822
    lo, hi = r["greedy flip rate σ=20"]["delta_ci"]
    assert (round(lo, 3), round(hi, 3)) == (-0.234, 0.006)
