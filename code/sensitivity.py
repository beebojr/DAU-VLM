"""Sensitivity + exploratory analyses of the Week-1 gate (spec §12: grids are sensitivity-only). CPU only.

NOTHING HERE CHANGES THE PRE-REGISTERED VERDICT. The primary result is run_gate.py on PRIMARY_CLUSTER_CONFIG
(K04 run 2, 2026-10-26: u_vis 0.697 vs SE_txt 0.715 -> directional FAIL). This script answers three questions
about that result, all fixed in code before it was first run (2026-10-26, journal Session 10 cont. 2):

  A. SENSITIVITY GRID (spec §12, allowed): does the conclusion depend on the clustering settings the anchors
     showed to be fragile? Grid = question_variant {with_q, no_q} x nli_mode {mean, min, max} x
     cut {0.3, 0.4, 0.5, 0.6, 0.7}; linkage and every other field = primary. 30 configs, one of them the primary
     (must reproduce run_gate exactly). SE baselines depend only on the variant (argmax rule, no cut).
     Paired bootstrap B = 2000 per config (seed 20261018) to keep the run short; the primary keeps B = 10000.
     30 looks at the same 500 items: a config that "wins" here is a hypothesis for NEW items, not a result.
  B. EXPLORATORY LABEL (not pre-registered): the strict VQA label marks e.g. "American flag." wrong against
     refs `american`/`usa`. A containment rule (a ref matches if it equals the answer or appears in it as whole
     words, or vice versa, after VQA normalization) shows how much label noise could move the primary comparison.
     It is more lenient and can be wrong the other way ("No cigarette" contains "cigarette").
  C. POWER: bootstrap SD of the primary delta, and the smallest true gain the pilot detects with 80% power at
     two-sided alpha = 0.05 (~2.8 SD), compared with the VSE paper's gain (0.783 - 0.702 = 0.081).

Usage: python code/sensitivity.py [--k01 PATH] [--nli PATH] [--out-dir DIR] [--n-boot 2000]
Outputs: signals_K01.sensitivity.json and signals_K01.sensitivity.md next to the other gate files.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_gate
from signals import PRIMARY_CLUSTER_CONFIG, NLIConfig, _refs_list, _vqa_norm, auroc_gate

VARIANTS = ("with_q", "no_q")
NLI_MODES = ("mean", "min", "max")
CUTS = (0.3, 0.4, 0.5, 0.6, 0.7)
PAPER_GAIN = 0.783 - 0.702          # VSE paper, A-OKVQA, Qwen2.5-VL-7B: VSE vs SE (handbook §8)
SEED = 20261018


def grid():
    for v in VARIANTS:
        for m in NLI_MODES:
            for c in CUTS:
                yield dataclasses.replace(PRIMARY_CLUSTER_CONFIG, question_variant=v, nli_mode=m, cut=c)


def _is_primary(cc) -> bool:
    return cc == PRIMARY_CLUSTER_CONFIG


def _words_in(needle: str, hay: str) -> bool:
    return bool(needle) and re.search(rf"(?<!\S){re.escape(needle)}(?!\S)", hay) is not None


def containment_acc(a0, refs) -> float:
    """Exploratory lenient label: a ref matches if equal to, or whole-word contained in, the answer (or vice versa)."""
    pred = _vqa_norm(a0)
    if not pred:
        return 0.0
    m = 0
    for r in _refs_list(refs):
        rn = _vqa_norm(r)
        if rn and (rn == pred or _words_in(rn, pred) or _words_in(pred, rn)):
            m += 1
    return min(m / 3.0, 1.0)


def _boot_deltas(a, b, y, n_boot, seed=SEED):
    """Same resampling scheme as signals.auroc_gate (paired over items, same seed) - returns the deltas."""
    a, b, y = np.asarray(a, float), np.asarray(b, float), np.asarray(y, int)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            out.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    return np.asarray(out)


def _valid(sig):
    return sig[np.isfinite(sig[run_gate.GATE_COLS].to_numpy(float)).all(axis=1)]


def run(k01_path, nli_path, n_boot=2000, primary_n_boot=10000):
    k01, nli, _ = run_gate.load_inputs(k01_path, nli_path)
    nli_cfg = NLIConfig()
    rows, primary_sig = [], None
    for cc in grid():
        s = _valid(run_gate.build_signals(k01, nli, nli_cfg, cc))
        nb = primary_n_boot if _is_primary(cc) else n_boot
        main = auroc_gate(s["u_vis"], s["se_strict_txt"], s["error"], n_boot=nb)
        vt = auroc_gate(s["u_vis"], s["u_txt"], s["error"], n_boot=nb)
        rows.append({"question_variant": cc.question_variant, "nli_mode": cc.nli_mode, "cut": cc.cut,
                     "primary": _is_primary(cc), "n_valid": int(len(s)), "n_boot": nb,
                     "auroc_u_vis": main["auroc_a"], "auroc_u_txt": vt["auroc_b"], "auroc_se_txt": main["auroc_b"],
                     "auroc_se_vis": float(roc_auc_score(s["error"], s["se_strict_vis"])),
                     "delta_uvis_se_txt": main["delta"], "ci_uvis_se_txt": [main["ci_lo"], main["ci_hi"]],
                     "delta_uvis_utxt": vt["delta"], "ci_uvis_utxt": [vt["ci_lo"], vt["ci_hi"]]})
        if _is_primary(cc):
            primary_sig = s
    deltas = [r["delta_uvis_se_txt"] for r in rows]
    grid_summary = {
        "n_configs": len(rows),
        "n_uvis_beats_se_txt": int(sum(d > 0 for d in deltas)),
        "n_ci_excludes_zero_positive": int(sum(r["ci_uvis_se_txt"][0] > 0 for r in rows)),
        "n_ci_excludes_zero_negative": int(sum(r["ci_uvis_se_txt"][1] < 0 for r in rows)),
        "delta_range": [float(min(deltas)), float(max(deltas))],
        "best": max(rows, key=lambda r: r["delta_uvis_se_txt"]),
    }

    # B. exploratory label (primary config only)
    s = primary_sig.copy()
    kk = k01.loc[s["item_id"]]
    s["acc_contain"] = [containment_acc(a, r) for a, r in zip(kk["a0"], kk["refs"])]
    s["error_contain"] = (s["acc_contain"] < 0.5).astype(int)
    flips = s["error"] != s["error_contain"]
    lab = {"error_prevalence_strict": float(s["error"].mean()), "error_prevalence_contain": float(s["error_contain"].mean()),
           "n_label_flips": int(flips.sum()),
           "primary_under_contain": auroc_gate(s["u_vis"], s["se_strict_txt"], s["error_contain"], n_boot=n_boot),
           "u_txt_vs_se_txt_under_contain": auroc_gate(s["u_txt"], s["se_strict_txt"], s["error_contain"], n_boot=n_boot),
           "agree_subset": auroc_gate(s.loc[~flips, "u_vis"], s.loc[~flips, "se_strict_txt"], s.loc[~flips, "error"], n_boot=n_boot),
           "agree_subset_n": int((~flips).sum()),
           "flip_examples": [{"question": q, "a0": a, "refs": sorted({str(x) for x in np.asarray(r).ravel()})[:6]}
                             for q, a, r in zip(kk.loc[flips.values, "question"][:8], kk.loc[flips.values, "a0"][:8],
                                                kk.loc[flips.values, "refs"][:8])]}

    # C. power of the pilot (primary config, B = 10000)
    d = _boot_deltas(primary_sig["u_vis"], primary_sig["se_strict_txt"], primary_sig["error"], primary_n_boot)
    sd = float(d.std(ddof=1))
    power = {"boot_sd_delta": sd, "mde_80pct_power": 2.8 * sd, "paper_gain": PAPER_GAIN,
             "paper_gain_in_sd": PAPER_GAIN / sd if sd > 0 else float("nan"),   # sd = 0 only for degenerate (constant) signals
             "observed_delta": float(roc_auc_score(primary_sig["error"], primary_sig["u_vis"])
                                     - roc_auc_score(primary_sig["error"], primary_sig["se_strict_txt"]))}
    return {"WARNING": "sensitivity/exploratory only - the pre-registered verdict is run_gate.py on the primary config",
            "grid": rows, "grid_summary": grid_summary, "label_exploratory": lab, "power": power}


def to_markdown(res) -> str:
    g, L, P = res["grid_summary"], res["label_exploratory"], res["power"]
    out = ["# Week-1 gate - sensitivity and exploratory analyses", "",
           f"> {res['WARNING']}.", "",
           "## A. Sensitivity grid (spec §12): AUROC(u_vis) - AUROC(SE_txt)", "",
           "| variant | nli_mode | cut | u_vis | u_txt | SE_txt | delta | 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for r in res["grid"]:
        tag = " **(primary)**" if r["primary"] else ""
        out.append(f"| {r['question_variant']} | {r['nli_mode']} | {r['cut']}{tag} | {r['auroc_u_vis']:.3f} | {r['auroc_u_txt']:.3f} | "
                   f"{r['auroc_se_txt']:.3f} | {r['delta_uvis_se_txt']:+.3f} | [{r['ci_uvis_se_txt'][0]:+.3f}, {r['ci_uvis_se_txt'][1]:+.3f}] |")
    b = g["best"]
    out += ["", f"u_vis > SE_txt in **{g['n_uvis_beats_se_txt']}/{g['n_configs']}** configs; CI above 0 in "
            f"{g['n_ci_excludes_zero_positive']}, below 0 in {g['n_ci_excludes_zero_negative']}; delta range "
            f"[{g['delta_range'][0]:+.3f}, {g['delta_range'][1]:+.3f}]. Largest delta: {b['question_variant']}/{b['nli_mode']}/cut {b['cut']} "
            f"({b['delta_uvis_se_txt']:+.3f}) - a hypothesis for new items, not a result (30 looks at the same data).", "",
            "## B. Exploratory label (containment; not pre-registered)", "",
            f"Error prevalence strict {L['error_prevalence_strict']:.3f} -> containment {L['error_prevalence_contain']:.3f} "
            f"({L['n_label_flips']} labels flip).", "",
            f"- primary comparison under containment: u_vis {L['primary_under_contain']['auroc_a']:.3f} vs SE_txt "
            f"{L['primary_under_contain']['auroc_b']:.3f}, delta {L['primary_under_contain']['delta']:+.3f} "
            f"[{L['primary_under_contain']['ci_lo']:+.3f}, {L['primary_under_contain']['ci_hi']:+.3f}]",
            f"- items where both labels agree (n = {L['agree_subset_n']}): delta {L['agree_subset']['delta']:+.3f} "
            f"[{L['agree_subset']['ci_lo']:+.3f}, {L['agree_subset']['ci_hi']:+.3f}]", "",
            "Examples of flipped labels (strict wrong -> containment right, or the reverse):"]
    out += [f"- {e['question']} - a0 {e['a0']!r}; refs {e['refs']}" for e in L["flip_examples"]]
    out += ["", "## C. Power of the 500-item pilot", "",
            f"Bootstrap SD of the primary delta = {P['boot_sd_delta']:.4f}; smallest true gain detectable with 80% power "
            f"(two-sided alpha 0.05) ~ {P['mde_80pct_power']:.3f}. The VSE paper's gain is {P['paper_gain']:.3f} = "
            f"{P['paper_gain_in_sd']:.1f} SD; observed {P['observed_delta']:+.3f}."]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k01", default=str(run_gate.DEFAULT_K01))
    ap.add_argument("--nli", default=str(run_gate.DEFAULT_NLI))
    ap.add_argument("--out-dir", default=str(run_gate.CACHE))
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    t0 = time.time()
    res = run(a.k01, a.nli, a.n_boot)
    res["seconds"] = round(time.time() - t0, 1)
    res["input_sha256"] = {pathlib.Path(a.k01).name: run_gate.sha256_file(a.k01), pathlib.Path(a.nli).name: run_gate.sha256_file(a.nli)}
    res["file_sha256"] = {f: run_gate.sha256_file(run_gate.HERE / f) for f in ("sensitivity.py", "run_gate.py", "signals.py", "vse.py")}
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "signals_K01.sensitivity.json").write_text(json.dumps(res, indent=2, default=float))
    md = to_markdown(res)
    (out / "signals_K01.sensitivity.md").write_text(md, encoding="utf-8")
    print(md)
    return res


if __name__ == "__main__":
    main()
