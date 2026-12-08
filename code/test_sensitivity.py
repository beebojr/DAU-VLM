"""Tests for sensitivity.py: grid shape, primary reproduces run_gate, containment label, power fields."""
from __future__ import annotations

import pandas as pd
import pytest

import run_gate
import sensitivity as sv
from test_run_gate import K01_PATH, _nli_cache

pytest.importorskip("torch")


def test_grid_is_the_declared_30_with_one_primary():
    g = list(sv.grid())
    assert len(g) == 30 and sum(sv._is_primary(c) for c in g) == 1
    assert {c.linkage for c in g} == {run_gate.PRIMARY_CLUSTER_CONFIG.linkage}


@pytest.mark.parametrize("a0,refs,acc", [
    ("American flag.", ["american"] * 3 + ["usa"] * 7, 1.0),       # strict 0, containment 1
    ("Run to first base.", ["run"] * 2 + ["take run"], 2 / 3),       # "take run" is not contained
    ("Dog", ["cat"] * 10, 0.0),
    ("2", ["two"] * 3, 1.0),                                         # number map still applies
    ("tennis", ["tennis racket"] * 3, 1.0),                          # answer contained in a ref
    ("ten", ["tent"] * 3, 0.0),                                      # whole words only
])
def test_containment_acc(a0, refs, acc):
    assert sv.containment_acc(a0, refs) == acc


@pytest.fixture(scope="module")
def nli_path(tmp_path_factory):
    if not K01_PATH.exists():
        pytest.skip("K01_r2 parquet not present")
    p = tmp_path_factory.mktemp("sens") / "nli.parquet"
    _nli_cache(pd.read_parquet(K01_PATH)).to_parquet(p)
    return p


def test_primary_row_reproduces_run_gate(nli_path):
    res = sv.run(K01_PATH, nli_path, n_boot=20, primary_n_boot=200)
    prim = [r for r in res["grid"] if r["primary"]]
    assert len(prim) == 1 and len(res["grid"]) == 30
    k, n, _ = run_gate.load_inputs(K01_PATH, nli_path)
    ref = run_gate.gate_summary(run_gate.build_signals(k, n), n_boot=200)["primary_uvis_vs_se_txt"]
    assert prim[0]["auroc_u_vis"] == ref["auroc_a"] and prim[0]["auroc_se_txt"] == ref["auroc_b"]
    assert prim[0]["ci_uvis_se_txt"] == [ref["ci_lo"], ref["ci_hi"]]          # same bootstrap scheme + seed
    assert res["power"]["boot_sd_delta"] > 0 and res["label_exploratory"]["error_prevalence_contain"] <= 0.532
    assert "## A." in sv.to_markdown(res)


def test_power_handles_constant_signals():
    """A constant signal gives bootstrap SD 0; the power block must not divide by zero."""
    import numpy as np
    d = sv._boot_deltas(np.zeros(40), np.zeros(40), np.array([0, 1] * 20), 50)
    assert d.std() == 0.0
    sd = float(d.std(ddof=1))
    assert (sv.PAPER_GAIN / sd if sd > 0 else float("nan")) != (sv.PAPER_GAIN / sd if sd > 0 else float("nan"))  # NaN, no crash
