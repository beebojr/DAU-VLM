import math

import numpy as np
import pytest

import decision_policy as D


def norm(s):
    return s.strip().lower().rstrip(".")


def test_majority_basic_tie_empty_threshold():
    assert D.majority(["Dog", "cat", "dog.", "Cat", "dog"], norm, m=10, min_agree=3) == ("Dog", 3, True)
    # tie 2-2: the group whose first member comes earliest wins
    assert D.majority(["cat", "dog", "dog", "cat"], norm, min_agree=5)[0:2] == ("cat", 2)
    # empty answers never win, even if most common
    assert D.majority(["", "", "", "dog"], norm, min_agree=1) == ("dog", 1, True)
    assert D.majority(["", " "], norm) == ("", 0, False)
    # only the first m samples count
    assert D.majority(["a", "b", "b", "b"], norm, m=2, min_agree=1)[0] == "a"
    assert D.majority(["x"] * 4 + ["y"] * 6, norm, min_agree=5) == ("y", 6, True)
    assert D.majority(["x"] * 4 + ["y"] * 6, norm, m=5, min_agree=3) == ("x", 4, True)


def test_auroc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 200).astype(float); y = rng.random(200) < 0.4
    assert D.auroc(s, y) == pytest.approx(roc_auc_score(y, s))
    assert math.isnan(D.auroc([1, 2], [True, True]))


def test_choose_t_answer():
    s = np.array([0.1, 0.2, 0.2, 0.3, 0.9]); w = np.array([0, 0, 1, 0, 1], bool)
    # score<=0.1: 0/1; <=0.2: 1/3; <=0.3: 1/4; <=0.9: 2/5
    assert D.choose_t_answer(s, w, 0.25) == 0.3
    assert D.choose_t_answer(s, w, 0.0) == 0.1
    assert D.choose_t_answer(s, w, 0.40) == 0.9
    assert D.choose_t_answer(np.array([0.5, 0.6]), np.array([1, 1], bool), 0.2) == -math.inf


def test_actions_and_effects():
    s = np.array([0.1, 0.5, 0.5, 0.9]); ok = np.array([True, True, False, True])
    a = D.actions(s, 0.2, 0.8, ok)
    assert list(a) == ["answer", "retry", "abstain", "abstain"]
    assert list(D.actions(s, 0.2, 0.5, ok)) == ["answer", "abstain", "abstain", "abstain"]  # U >= t_abstain
    e = D.outcome_effects(a, np.array([1, 0, 1, 1], bool), np.array([0, 1, 0, 0], bool))
    assert list(e) == [1, 1, 0, 0]
    m = D.summarise(e)
    assert (m["answered"], m["risk"], m["phi1"], m["coverage"]) == (2, 0.0, 0.5, 0.5)
    assert D.summarise(np.zeros(3))["risk"] is None


def test_choose_t_abstain_prefers_smallest_on_ties_and_inf_available():
    s = np.linspace(0, 1, 11)
    ra0 = np.zeros(11, bool); rre = np.ones(11, bool); ok = np.ones(11, bool)
    # every retry is right -> retry everything above t_answer -> +inf (or the top percentile that includes all)
    t = D.choose_t_abstain(s, 0.05, ra0, rre, ok)
    acts = D.actions(s, 0.05, t, ok)
    assert (acts[s > 0.05] == "retry").all()
    # every retry is wrong -> no band: smallest cutoff above t_answer
    t2 = D.choose_t_abstain(s, 0.05, ra0, ~rre, ok)
    assert not (D.actions(s, 0.05, t2, ok) == "retry").any()


def test_split_sizes_and_stratification():
    for n, nw in ((500, 266), (545, 138)):
        w = np.zeros(n, bool); w[:nw] = True
        A, B = D.split_ab(w, D.SPLIT_SEED)
        assert len(set(A) & set(B)) == 0 and len(A) + len(B) == n
        assert len(B) == math.ceil(n / 2)
        assert abs(w[A].mean() - w[B].mean()) < 0.01


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    wrong = rng.random(n) < 0.4
    s1 = wrong * 1.0 + rng.normal(0, 1, n)
    s2 = wrong * 0.5 + rng.normal(0, 1, n)
    right_retry = rng.random(n) < np.where(wrong, 0.4, 0.9)
    ok = rng.random(n) < 0.7
    return D.Data(items=list(range(n)), signals={"s1": s1, "s2": s2}, right_a0=~wrong,
                  right_retry=right_retry, retry_ok=ok)


def test_evaluate_end_to_end_consistency():
    d = _synthetic()
    ev = D.evaluate(d, ["s1", "s2"], b=300)
    B = ev["n_B"]
    p0 = ev["policies"]["P0_always_answer"]
    assert p0["answered"] == B and p0["coverage"] == 1.0
    assert p0["phi1"] == pytest.approx((p0["right"] - p0["wrong"]) / B)
    assert ev["best_single"] == "s1"
    for p, m in ev["policies"].items():
        assert m["right"] + m["wrong"] == m["answered"]
        assert sum(m["counts"].values()) == B
        lo, hi = m["phi1_ci95"]
        assert lo <= m["phi1"] <= hi
    d31 = ev["diffs"]["P3_three_way - P1_best_single"]["delta"]
    assert d31 == pytest.approx(ev["policies"]["P3_three_way"]["phi1"] - ev["policies"]["P1_best_single"]["phi1"])
    h3 = ev["D_H3"]
    assert h3["wrong_to_right"] + h3["right_to_wrong"] + h3["same_right"] + h3["same_wrong"] == h3["retry_given"]
    assert ev["policies"]["P3_three_way"]["counts"].get("retry", 0) == h3["retry_given"]
    md = D.report_md("synthetic", ev)
    assert "D-H2" in md


def test_matched_coverage_policy():
    d = _synthetic(seed=5)
    r = D.run_once(d, ["s1", "s2"])
    k = int((r["actions"]["P3_three_way"] != "abstain").sum())
    m = r["actions"]["P2m_U_matched_coverage"]
    assert int((m == "answer").sum()) == k and set(m) <= {"answer", "abstain"}
    if 0 < k < len(m):   # the answered ones are exactly the k lowest U
        assert r["U_B"][m == "answer"].max() <= r["U_B"][m == "abstain"].min()
    ev = D.evaluate(d, ["s1", "s2"], b=200)
    assert ev["D_H2b"]["k"] == k
    assert ev["policies"]["P2m_U_matched_coverage"]["answered"] == k


def test_evaluate_is_deterministic():
    d = _synthetic(seed=3)
    a = D.evaluate(d, ["s1", "s2"], b=200); b = D.evaluate(d, ["s1", "s2"], b=200)
    assert a["policies"] == b["policies"] and a["t_answer"] == b["t_answer"]


def test_repeated_splits_shape():
    r = D.repeated_splits(_synthetic(), ["s1", "s2"], seeds=range(1, 6))
    assert r["n_splits"] == 5 and 0 <= r["d31_share_positive"] <= 1
