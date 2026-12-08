import numpy as np

import k18_eval as F
from test_g2_eval import _data


def test_concat_and_kappa():
    a, b = _data(n=100, seed=1), _data(n=50, seed=2)
    c = F.concat(a, b)
    assert len(c["U"]) == 150 and len(c["category"]) == 150
    k = F.kappa([1, 1, 0, 0], [1, 1, 0, 0])
    assert k["agree"] == 1.0 and abs(k["kappa"] - 1.0) < 1e-12


def test_evaluate_f_verdicts_follow_intervals():
    r = F.evaluate_f(F.concat(_data(seed=3), _data(seed=4)), _data(seed=5), 0.4114, b=300, gb=40)
    T = r["tests"]
    h1 = T["F-H1"]
    if h1["risk"] is not None:
        assert h1["verdict"] == ("kept" if h1["ci95"][1] <= 0.2 else "kept (point only)" if h1["risk"] <= 0.2 else "broken")
    for h in ("F-H2", "F-H3"):
        lo, d = T[h]["ci95"][0], T[h]["delta"]
        assert T[h]["verdict"] == ("supported" if lo is not None and lo > 0 else
                                   "directional" if d is not None and d > 0 else "not supported")
    assert set(T["holm"]) == {"F-H2", "F-H3"}
    assert abs(T["F-H2"]["delta"] - (r["test"]["Uv-cal"]["coverage"] - r["test"]["P2-cal"]["coverage"])) < 1e-12
    tw = r["three_way_uv"]
    if tw["request_precision"] is not None:
        assert abs(T["F-H3"]["delta"] - (tw["request_precision"] - T["F-H3"]["unanswerable_share"])) < 1e-12
    assert "K18" in F.report_f(r)


def test_robustness_treats_point_only_as_kept():
    lave = {"A": {"verdict": "kept"}, "B": {"verdict": "supported"}}
    vqa = {"A": {"verdict": "kept (point only)"}, "B": {"verdict": "directional"}}
    r = F.robustness(lave, vqa, ("A", "B"))
    assert r["rows"]["A"]["same"] and not r["rows"]["B"]["same"] and not r["label_robust"]
