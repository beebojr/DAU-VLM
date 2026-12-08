import numpy as np

import c_eval as C


def _case(n, rng, damaged):
    U = rng.uniform(0, 1, n); right = rng.uniform(size=n) > U * 0.7
    Ur = rng.uniform(0, 0.6, n) if damaged else U; rr = (rng.uniform(size=n) > Ur * 0.5) if damaged else right
    q = rng.uniform(size=n)
    X = rng.normal(size=(n, len(C.FEATS))); X[:, -1] = q
    return {"U": U, "right": right, "Ur": Ur, "right_r": rr, "q": q, "X": X, "Xn": X[:, :-1],
            "f1": rng.uniform(size=n) < (0.98 if damaged else 0.6), "f2": rng.uniform(size=n) < (0.9 if damaged else 0.1),
            "damaged": np.full(n, damaged)}


def _test(n=300, seed=3):
    rng = np.random.default_rng(seed)
    return {c: _case(n, rng, c != "clean") for c in C.CONDS}


def test_fit_ridge_recovers_a_linear_signal():
    rng = np.random.default_rng(0); X = rng.normal(size=(2000, 3)); g = 2 * X[:, 0] - X[:, 2] + 0.5
    m = C.fit_ridge(X, g, alpha=1e-6)
    assert np.allclose(C.predict(m, X), g, atol=1e-4)


def test_oracle_is_never_beaten_case_by_case():
    rng = np.random.default_rng(1); case = _case(500, rng, True); t = 0.4
    g = rng.normal(size=500)
    out = C.policies(case, t, g, g, 0.1)
    for p, (o, _) in out.items():
        if p != "P0":
            assert (out["ORACLE"][0] >= o).all(), p


def test_cost_threshold_and_clean_retakes():
    rng = np.random.default_rng(2); case = _case(400, rng, False); t = 0.4
    out = C.policies(case, t, np.full(400, 5.0), np.full(400, -5.0), 0.1)
    assert out["VOI"][1].all() and not out["VOI_noQ"][1].any()
    # a clean picture's retake is the same picture, so asking never changes its outcome
    assert (out["VOI"][0] == out["P2"][0]).all() and not out["ORACLE"][1].any()
    rq = out["RCQ"][1]
    assert (rq == (case["f1"] & (case["q"] < C.RCQ_T))).all()


def test_auroc():
    assert C.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert C.auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert C.auroc([1, 2], [1, 1]) is None


def test_utility():
    assert C.utility([1, -1, 0, 1], [1, 0, 0, 1], 0.1) == 100 * (1 - 1 + 0 + 1 - 0.2) / 4


def test_evaluate_runs_and_verdicts_follow_intervals():
    test = _test(); rng = np.random.default_rng(9)
    k = len(C.FEATS)
    mv = {"mean": [0.0] * k, "scale": [1.0] * k, "coef": list(rng.normal(size=k) * 0.3), "intercept": 0.05}
    mn = {"mean": [0.0] * (k - 1), "scale": [1.0] * (k - 1), "coef": list(rng.normal(size=k - 1) * 0.3), "intercept": 0.05}
    r = C.evaluate(test, 0.4, mv, mn, b=300)
    T = r["tests"]
    for h in ("C-H1", "C-H3"):
        lo, d = T[h]["ci95"][0], T[h]["delta_utility_per_100"]
        assert T[h]["verdict"] == ("supported" if lo > 0 else "directional" if d > 0 else "not supported")
    hi, d2 = T["C-H2"]["ci95"][1], T["C-H2"]["delta"]
    assert T["C-H2"]["verdict"] == ("kept" if hi < 0.03 else "kept (point only)" if d2 < 0.03 else "broken")
    assert set(T["holm"]) == {"C-H1", "C-H3"}
    P = r["pooled"]
    assert P["P2"]["requests_per_100"] == 0 and P["ORACLE"]["harmful"] == 0
    assert abs(r["c_curve"]["0.0"]["P2"] - 100 * np.mean([np.where(test[c]["U"] <= 0.4, C.score(test[c]["right"]), 0)
                                                           for c in C.CONDS])) < 1e-9
    assert r["c_curve"]["0.1"]["RC1"] == P["RC1"]["utility_per_100"]
    assert "Proposal C" in C.report(r, {"frozen_voi_sha256": "x" * 12, "k15_sha256": "y" * 12, "q_missing_train": 0})


def test_q_table_missing_becomes_half(tmp_path):
    p = tmp_path / "k.csv"
    p.write_text("split,item,cond,q,yes_logit,no_logit,nonfinite\nfresh,1,clean,0.9,1,0,False\nfresh,2,clean,,,,True\n")
    qt = C.q_table(p); q, miss = C._q(qt, "fresh", [1, 2], "clean")
    assert list(q) == [0.9, 0.5] and miss == 1
