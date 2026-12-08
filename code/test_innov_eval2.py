import numpy as np
import innov_eval2 as X


def test_identical_variants_have_zero_difference():
    d, _ = X.load("7B")
    r = X.auroc_diff(d, X.FULL, X.FULL, b=200)
    assert r["delta"] == 0 and r["ci95"] == [0.0, 0.0]


def test_full_model_matches_d02_and_d03_auroc():
    assert round(X.D.auroc(*X.fit_scores(X.load("7B")[0], X.FULL)), 3) == 0.798     # D02 report
    assert round(X.D.auroc(*X.fit_scores(X.load("3B")[0], X.FULL)), 3) == 0.796     # D03 report


def test_both_models_cover_the_same_questions():
    assert X.load("7B")[0].items == X.load("3B")[0].items
