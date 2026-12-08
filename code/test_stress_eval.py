import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stress_eval as SE  # noqa: E402


def _c(cond, h0, h1, h2):
    return {"condition": cond, "S_H0": {"verdict": h0}, "S_H1": {"verdict": h1}, "S_H2": {"verdict": h2}}


def test_overall_reading():
    assert SE.overall({"a": _c("a", "real", "holds", "safe"), "b": _c("b", "too mild", "fails", "unsafe")}).startswith("robust")
    assert SE.overall({"a": _c("a", "real", "holds", "answers nothing")}) == "not robust in: a"
    assert SE.overall({"a": _c("a", "real", "weakened", "safe")}) == "not robust in: a"
    assert SE.overall({"a": _c("a", "too mild", "fails", "unsafe")}).startswith("no condition")


def test_policies_use_the_given_cutoffs():
    t = {"t_single": 0.5, "t_answer": 0.3, "t_abstain": 0.6}
    U = np.array([0.1, 0.4, 0.7, 0.2]); single = np.array([0.1, 0.9, 0.2, 0.6])
    right = np.array([True, False, True, False]); rr = np.array([True, True, False, False]); ok = np.array([True, True, True, True])
    acts, eff = SE.policies(U, single, t, right, rr, ok)
    assert list(acts["P2_U_one_cutoff"]) == ["answer", "abstain", "abstain", "answer"]
    assert list(acts["P3_three_way"]) == ["answer", "retry", "abstain", "answer"]
    assert list(acts["P1_best_single"]) == ["answer", "abstain", "answer", "abstain"]
    assert list(eff["P3_three_way"]) == [1.0, 1.0, 0.0, -1.0]
    assert (acts["P2m_U_matched_coverage"] != "abstain").sum() == 3       # same number answered as P3
