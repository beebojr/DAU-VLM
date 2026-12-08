"""Tests for run_gate.py (signals plan Task 10). CPU; needs torch only for the fixture that builds a
synthetic NLI cache through the REAL nli.score_item (fake word-overlap model instead of DeBERTa).

The AUROC values produced here are meaningless (fake NLI model); the tests check the plumbing:
K01 <-> NLI join and its guards, signal realization on the real K01_r2 schema, the gate rule,
the undefined-items stop, and the outputs/provenance.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import run_gate
from signals import NLIConfig

torch = pytest.importorskip("torch")

K01_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "cache" / "inference_cache_K01_r2.parquet"
CLASS_INDEX = {"contradiction": 0, "neutral": 1, "entailment": 2}


class _Enc(dict):
    def to(self, device):
        return self


class _Tok:
    def __call__(self, P, H, return_tensors=None, truncation=None, padding=None, max_length=None):
        return _Enc(P=list(P), H=list(H))


class _Out:
    pass


class _OverlapNLI:
    """Entailment iff the hypothesis words are a subset of the premise words (question words are shared)."""
    def __call__(self, P, H):
        rows = []
        for p, h in zip(P, H):
            ps, hs = set(p.lower().split()), set(h.lower().split())
            if hs <= ps:
                rows.append([-4.0, 0.0, 4.0])
            else:
                rows.append([4.0, 0.0, -4.0])
        o = _Out()
        o.logits = torch.tensor(rows)
        return o


def _nli_cache(k01: pd.DataFrame) -> pd.DataFrame:
    import nli
    cfg = NLIConfig()
    return pd.DataFrame([nli.score_item(it, _OverlapNLI(), _Tok(), cfg, "cpu", CLASS_INDEX)
                         for it in k01.to_dict("records")])


@pytest.fixture(scope="module")
def real_inputs(tmp_path_factory):
    if not K01_PATH.exists():
        pytest.skip("K01_r2 parquet not present")
    d = tmp_path_factory.mktemp("gate")
    k01 = pd.read_parquet(K01_PATH)
    nli_df = _nli_cache(k01)
    nli_path = d / "nli_cache_K01.parquet"
    nli_df.to_parquet(nli_path)
    return d, k01, nli_df, nli_path


def test_end_to_end_on_real_k01_schema(real_inputs, tmp_path):
    d, k01, nli_df, nli_path = real_inputs
    s = run_gate.main(["--k01", str(K01_PATH), "--nli", str(nli_path), "--out-dir", str(tmp_path), "--n-boot", "200"])
    sig = pd.read_parquet(tmp_path / "signals_K01.parquet")
    assert len(sig) == len(k01) == 500
    assert s["coverage"] == {"n_k01": 500, "n_nli": 500, "n_missing": 0}
    assert set(run_gate.GATE_COLS) <= set(sig.columns)
    assert (sig["row_txt_cfg_hash"] == sig["row_vis_cfg_hash"]).all()
    # the label column reproduces the recorded K01_r2 error prevalence (spec §20 item 13: 53.2%)
    assert sig["error"].mean() == pytest.approx(0.532, abs=1e-9)
    side = json.loads((tmp_path / "signals_K01.sidecar.json").read_text())
    assert side["gate_verdict"].startswith(("PASS", "FAIL"))
    assert set(side["provenance"]["input_sha256"]) == {"inference_cache_K01_r2.parquet", "nli_cache_K01.parquet"}
    assert len(json.loads((tmp_path / "signals_K01.spotcheck.json").read_text())) == 20
    for key in ("primary_uvis_vs_se_txt", "table6_se_txt_vs_u_txt", "u_vis_vs_u_txt", "uvis_vs_se_vis",
                "sens_acc_gt0_uvis_vs_se_txt"):
        assert 0.0 <= side[key]["auroc_a"] <= 1.0 and side[key]["n_used"] == side["n_valid"]


def test_deterministic(real_inputs, tmp_path):
    d, k01, nli_df, nli_path = real_inputs
    a = run_gate.main(["--k01", str(K01_PATH), "--nli", str(nli_path), "--out-dir", str(tmp_path / "a"), "--n-boot", "100"])
    b = run_gate.main(["--k01", str(K01_PATH), "--nli", str(nli_path), "--out-dir", str(tmp_path / "b"), "--n-boot", "100"])
    for x in (a, b):
        x.pop("provenance"); x.pop("gate_seconds")   # timing varies run to run
    assert a == b


def test_misaligned_row_is_refused(real_inputs, tmp_path):
    d, k01, nli_df, nli_path = real_inputs
    bad = k01.copy()
    bad.at[bad.index[7], "question"] = bad.loc[bad.index[7], "question"] + " (edited)"
    p = tmp_path / "k01_bad.parquet"
    bad.to_parquet(p)
    with pytest.raises(ValueError, match="misaligned"):
        run_gate.main(["--k01", str(p), "--nli", str(nli_path), "--out-dir", str(tmp_path), "--n-boot", "10"])


def test_partial_cache_refused_unless_allowed(real_inputs, tmp_path):
    d, k01, nli_df, nli_path = real_inputs
    p = tmp_path / "nli_partial.parquet"
    nli_df.iloc[:300].to_parquet(p)
    with pytest.raises(ValueError, match="covers 300/500"):
        run_gate.main(["--k01", str(K01_PATH), "--nli", str(p), "--out-dir", str(tmp_path), "--n-boot", "10"])
    s = run_gate.main(["--k01", str(K01_PATH), "--nli", str(p), "--out-dir", str(tmp_path), "--n-boot", "10",
                       "--allow-partial"])
    assert s["coverage"] == {"n_k01": 500, "n_nli": 300, "n_missing": 200} and s["n_items"] == 300


def test_duplicate_and_foreign_ids_refused(real_inputs, tmp_path):
    d, k01, nli_df, nli_path = real_inputs
    dup = tmp_path / "dup.parquet"
    pd.concat([nli_df, nli_df.iloc[:1]]).to_parquet(dup)
    with pytest.raises(ValueError, match="duplicate"):
        run_gate.load_inputs(K01_PATH, dup)
    foreign = nli_df.copy()
    foreign.loc[foreign.index[0], "item_id"] = 10**9
    fp = tmp_path / "foreign.parquet"
    foreign.to_parquet(fp)
    with pytest.raises(ValueError, match="not in K01"):
        run_gate.load_inputs(K01_PATH, fp)


def test_nli_hash_mismatch_refused(real_inputs):
    d, k01, nli_df, nli_path = real_inputs
    k, n, _ = run_gate.load_inputs(K01_PATH, nli_path)
    n = n.copy()
    n.iloc[0, n.columns.get_loc("nli_hash")] = "0" * 16
    with pytest.raises(ValueError, match="nli_hash mismatch"):
        run_gate.build_signals(k, n)


def _sig(u_vis, se_txt, err, n_nan=0):
    n = len(err)
    sig = pd.DataFrame({"u_vis": u_vis, "u_txt": np.linspace(0, 1, n), "se_strict_txt": se_txt,
                        "se_strict_vis": np.linspace(1, 0, n), "error": err, "error_sens": err})
    if n_nan:
        sig.loc[: n_nan - 1, "u_vis"] = np.nan
    return sig


def test_gate_rule_direction():
    rng = np.random.default_rng(0)
    err = np.array([0, 1] * 50)
    good = err + rng.normal(0, 0.1, 100)       # u_vis tracks errors
    noise = rng.normal(0, 1, 100)              # SE_txt does not
    assert run_gate.gate_summary(_sig(good, noise, err), n_boot=100)["gate_verdict"].startswith("PASS")
    assert run_gate.gate_summary(_sig(noise, good, err), n_boot=100)["gate_verdict"].startswith("FAIL")


def test_undefined_above_5pct_stops():
    err = np.array([0, 1] * 50)
    s = run_gate.gate_summary(_sig(err.astype(float), err.astype(float), err, n_nan=6), n_boot=50)
    assert s["undefined_frac"] == 0.06 and s["gate_verdict"].startswith("STOP")
    assert "primary_uvis_vs_se_txt" not in s                     # spec §10: no AUROC before investigating
    assert s["undefined_by_signal"] == {"u_txt": 0, "u_vis": 6, "se_strict_txt": 0, "se_strict_vis": 0}
    # exactly 5% is NOT above the limit (the plan listing's 1 - mean gave 0.050000000000000044 here)
    s = run_gate.gate_summary(_sig(err.astype(float), err.astype(float), err, n_nan=5), n_boot=50)
    assert s["undefined_frac"] == 0.05 and s["gate_verdict"].startswith(("PASS", "FAIL"))


def test_infinite_signal_counts_as_undefined():
    err = np.array([0, 1] * 50)
    sig = _sig(err.astype(float), err.astype(float), err)
    sig.loc[:9, "se_strict_txt"] = np.inf                        # spec §7 says FINITE; notna() would keep these
    s = run_gate.gate_summary(sig, n_boot=20)
    assert s["n_valid"] == 90 and s["undefined_by_signal"]["se_strict_txt"] == 10


def test_single_class_is_invalid_not_fail():
    err = np.ones(40, dtype=int)                                 # every answer wrong: AUROC undefined
    s = run_gate.gate_summary(_sig(np.linspace(0, 1, 40), np.linspace(1, 0, 40), err), n_boot=20)
    assert s["gate_verdict"].startswith("INVALID") and "primary_uvis_vs_se_txt" not in s


def test_stop_exits_nonzero_but_keeps_outputs(real_inputs, tmp_path):
    d, k01, nli_df, nli_path = real_inputs
    p = tmp_path / "nli_short.parquet"
    # make u_vis undefined for 30/500 items (6%): with fewer than min_valid=8 samples left the signal is NaN
    k = k01.copy()
    for i in k.index[:30]:
        k.at[i, "answers_vis"] = np.array([""] * 10, dtype=object)
    kp = tmp_path / "k01_short.parquet"
    k.to_parquet(kp)
    _nli_cache(k).to_parquet(p)
    with pytest.raises(SystemExit, match="STOP"):
        run_gate.main(["--k01", str(kp), "--nli", str(p), "--out-dir", str(tmp_path / "o"), "--n-boot", "10"])
    side = json.loads((tmp_path / "o" / "signals_K01.sidecar.json").read_text())
    assert side["undefined_by_signal"]["u_vis"] == 30 and (tmp_path / "o" / "signals_K01.parquet").exists()


def test_results_table_lists_all_comparisons(real_inputs, tmp_path):
    d, k01, nli_df, nli_path = real_inputs
    run_gate.main(["--k01", str(K01_PATH), "--nli", str(nli_path), "--out-dir", str(tmp_path), "--n-boot", "20"])
    table = (tmp_path / "signals_K01.gate_table.md").read_text(encoding="utf-8")
    assert table.count("\n| ") == 1 + 5 and "Verdict:" in table and "(primary)" in table
