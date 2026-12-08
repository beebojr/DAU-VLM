"""Tests for code/reproduce_all.py. The full rebuild (about 3 minutes) runs only with RUN_SLOW=1."""
import math
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce_all as RA  # noqa: E402


def test_compare_equal_within_tolerance():
    assert RA.compare({"a": 0.1 + 0.2, "b": [1, 2], "t": "x"}, {"a": 0.3, "b": [1, 2], "t": "x"}) == []


def test_compare_finds_number_text_and_shape_changes():
    d = RA.compare({"a": 0.31, "t": "x", "l": [1], "only_new": 1}, {"a": 0.30, "t": "y", "l": [1, 2]})
    assert any(x.startswith("/a:") for x in d) and any(x.startswith("/t:") for x in d)
    assert any("length" in x for x in d) and any("only in new" in x for x in d)


def test_compare_inf_nan_none_and_skip():
    assert RA.compare({"x": "inf", "y": float("nan"), "z": None}, {"x": float("inf"), "y": float("nan"), "z": None}) == []
    assert RA.compare({"x": "inf"}, {"x": 3.0}) != []
    assert RA.compare({"meta": {"t": 1}}, {"meta": {"t": 2}}) == []          # run metadata (timings) is not compared
    assert RA.compare(True, False) != [] and RA.compare(True, True) == []      # booleans compare exactly


def test_agreement_known_values():
    rows = [(1, 1), (0, 0), (0, 1), (1, 0.5)]
    a = RA.agreement(rows)
    assert a["exact_agree"] == 2 and a["binary_agree"] == 2
    assert a["judge0_human1"] == 1 and a["judge1_human_lt1"] == 1
    assert math.isclose(a["kappa_binary"], 0.0, abs_tol=1e-12)                # 50% agreement at 50% base rates
    lo, hi = a["exact_wilson95"]
    assert 0 < lo < 0.5 < hi < 1


def test_handcheck_matches_the_journal():
    r = RA.handcheck()
    assert r["diff"] == [], r["diff"]
    assert r["new"]["exact_agree"] == 45 and r["new"]["n"] == 60


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="full rebuild takes ~3 min; set RUN_SLOW=1")
def test_full_rebuild(tmp_path):
    assert RA.main([str(tmp_path)]) == 0
    assert "all reproduced" in (tmp_path / "THESIS_NUMBERS.md").read_text()
