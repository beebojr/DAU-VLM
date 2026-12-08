import numpy as np

import vizwiz_eval as VZ


def _data(n=400, seed=4):
    rng = np.random.default_rng(seed)
    unans = rng.uniform(size=n) < 0.25
    U = np.clip(rng.uniform(size=n) * 0.8 + 0.3 * unans, 0, 1)
    right = (rng.uniform(size=n) > U) & ~unans
    q = np.clip(rng.uniform(size=n) - 0.4 * unans, 0, 1)
    d = {"U": U, "q": q, "right": right, "unans": unans, "f1": rng.uniform(size=n) < 0.5,
         "category": np.where(unans, "unanswerable", rng.choice(["yes/no", "number", "other"], n))}
    for k in VZ.SIG:
        d[k] = U + rng.normal(scale=0.3, size=n)
    return d


def test_three_way_actions():
    a = VZ.three_way([0.1, 0.9, 0.9], 0.4, [True, True, False])
    assert list(a) == [0, 1, 2]


def test_action_table_counts():
    act = np.array([0, 1, 2, 0, 1]); unans = np.array([0, 1, 1, 1, 0], bool); right = np.array([1, 0, 0, 0, 0], bool)
    r = VZ.action_table(act, unans, right)
    assert r["table"]["answerable"] == {"answer": 1, "request": 1, "abstain": 0}
    assert r["table"]["unanswerable"] == {"answer": 1, "request": 1, "abstain": 1}
    assert r["request_precision"] == 0.5 and abs(r["request_recall"] - 1 / 3) < 1e-12
    assert r["wrong_answers_to_unanswerable"] == 1 and r["needless_requests_answerable"] == 1


def test_evaluate_verdicts_follow_intervals():
    r = VZ.evaluate(_data(), 0.4, b=300)
    T = r["tests"]
    for h in ("V-H1", "V-H2", "V-H3"):
        lo, d = T[h]["ci95"][0], T[h]["delta"]
        assert T[h]["verdict"] == ("supported" if lo > 0 else "directional" if d > 0 else "not supported")
    assert set(T["holm"]) == {"V-H1", "V-H2", "V-H3"}
    assert abs(T["V-H2"]["delta"] - (T["V-H2"]["risk_P0"] - T["V-H2"]["risk_P2"])) < 1e-12
    assert r["decision"]["P0"]["coverage"] == 1.0
    assert sum(r["by_category"][c]["n"] for c in r["by_category"]) == r["n"]
    assert "VizWiz" in VZ.report(r)
