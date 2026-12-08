"""CPU tests for k06_vse_rep (no model): signals from a fake NLI scorer, labels, verdict rules, analysis."""
import json
import math
import random

import numpy as np
import pytest

import k06_vse_rep as K

ENT = 2      # entailment index used by the fake scorer (contradiction 0, neutral 1, entailment 2)


def scorer_groups(group_of):
    """Fake NLI: entailment iff both answers are in the same group (by first word), contradiction otherwise."""
    def score(pairs, U):
        L = np.zeros((U, U, 3), np.float32)
        for k, (p, h) in enumerate(pairs):
            i, j = divmod(k, U)
            same = group_of(p) == group_of(h)
            L[i, j] = [0, 0, 9] if same else [9, 0, 0]
        return L
    return score


def first_word_after_question(text):
    return text.split("?")[-1].strip().split()[0].lower()


SC = scorer_groups(first_word_after_question)


def rec(clean, noisy, item=600):
    return {"item": item, "question": "What is it?", "clean_sampled": clean, "noisy_sampled": noisy}


def test_identical_answers_give_zero_uncertainty():
    r = K.signals_for_item(rec(["dog"] * 10, ["dog"] * 10), SC, ENT)
    assert r["proto_base"] == pytest.approx(0.0) and r["se_base"] == pytest.approx(0.0)
    assert r["vse"] == pytest.approx(0.0) and r["se_t"] == pytest.approx(0.0)
    assert r["uniq_clean"] == 1


def test_paraphrases_in_one_group_count_as_one_meaning():
    clean = ["dog", "dog running", "Dog.", "dog sitting", "dog", "dog", "dog", "dog", "dog", "dog"]
    r = K.signals_for_item(rec(clean, clean), SC, ENT)
    assert r["se_base"] == pytest.approx(0.0)            # one meaning cluster
    assert r["uniq_clean"] == 3                           # "dog", "dog running", "dog sitting" (Dog. normalises)


def test_noisy_disagreement_raises_noisy_signals_only():
    noisy = ["dog"] * 5 + ["cat"] * 5
    r = K.signals_for_item(rec(["dog"] * 10, noisy), SC, ENT)
    assert r["se_base"] == pytest.approx(0.0) and r["proto_base"] == pytest.approx(0.0)
    assert r["se_t"] == pytest.approx(math.log(2)) and r["vse"] > 0.4


def test_labels():
    lab = K.labels("A dog is sitting on the couch.", ["dog"] * 10, 1.0)
    assert lab == {"error": 0, "lave_score": 1.0, "error_vqa": 1, "error_contains": 0}
    assert K.labels("cat", ["dog"] * 10, 0.0)["error"] == 1
    assert K.labels("cat", ["dog"] * 10, 0.5)["error"] == 0          # 0.5 counts as correct (pre-declared)
    assert not K.contains_ref("hotdog stand", ["dog"])                # whole words only


@pytest.mark.parametrize("auc,d_noise,n,expected", [
    ({"vse": 0.78, "se_base": 0.70}, 0.06, 545, "REPLICATES"),
    ({"vse": 0.76, "se_base": 0.77}, 0.05, 545, "PARTIAL"),          # high VSE but not above SE
    ({"vse": 0.70, "se_base": 0.71}, 0.00, 545, "DOES_NOT_REPLICATE"),
    ({"vse": 0.80, "se_base": 0.70}, 0.10, 299, "INCOMPLETE"),
])
def test_verdict_rules(auc, d_noise, n, expected):
    assert K.verdict(auc, auc["vse"] - auc["se_base"], d_noise, n, 545)[0] == expected


def _synthetic_rows(n, vse_good, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        err = int(rng.random() < 0.5)
        base = rng.random()
        rows.append({"item": 600 + i, "error": err, "error_vqa": err, "error_contains": 1 - err if i % 7 == 0 else err,
                     "se_base": base + 0.3 * err, "proto_base": base + 0.3 * err, "se_t": base + 0.3 * err,
                     "vse": (rng.random() + (2.0 * err if vse_good else 0.0)), "uniq_clean": 4, "uniq_noisy": 5})
    return rows


def test_analyze_replicates_and_writes(tmp_path):
    rep = K.analyze(_synthetic_rows(400, vse_good=True), meta={"test": True}, out_dir=tmp_path, b=200)
    assert rep["verdict"] == "REPLICATES" and rep["n_used"] == 400
    saved = json.load(open(tmp_path / "k06_report.json"))
    assert saved["verdict"] == "REPLICATES"
    assert "Verdict: REPLICATES" in (tmp_path / "k06_report.md").read_text()


def test_analyze_drops_nan_rows_and_flags_incomplete():
    rows = _synthetic_rows(320, vse_good=False)
    for r in rows[:40]:
        r["vse"] = float("nan")
    rep = K.analyze(rows, b=100)
    assert rep["n_used"] == 280 and rep["verdict"] == "INCOMPLETE"


def test_constants_match_predeclaration():
    assert (K.M, K.TEMP, K.SIGMA, K.MAX_NEW_TOKENS) == (10, 1.0, 20, 32)
    assert list(K.ITEMS)[0] == 600 and list(K.ITEMS)[-1] == 1144 and len(K.ITEMS) == 545
    assert (K.VSE_MIN, K.NOISE_MIN, K.MIN_ITEMS) == (0.753, 0.03, 300)
