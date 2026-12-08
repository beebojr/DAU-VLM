"""K06: paper-faithful VSE replication on the untouched A-OKVQA questions 600-1144 (analysis side, CPU-testable).

Pre-declared in docs/K06_VSE_replication_PREDECLARATION.md (27 Oct 2026, before any K06 answer existed).

What changes compared with K01_r2/r3 (all at once, one configuration, run once):
  fp16 Qwen2.5-VL-7B (not 4-bit) | the question only (no short-answer instruction) | up to 32 new tokens (not 8) |
  correctness = official LAVE code with Flan-T5-XL (validated in R04), correct iff score >= 0.5 |
  items 600-1144 | a new noisy view per sampled answer (VSE Algorithm 1).
Unchanged: greedy a0; M = 10 samples at T = 1.0 on the clean image and on noisy views; sigma = 20 on 0-255, clipped;
DeBERTa-v2-xlarge-mnli; primary clustering config (with_q template); SE = strict bidirectional entailment.

This module holds everything except the GPU calls, so it can be tested on CPU:
  * the constants the notebook uses (items, M, T, sigma, token limit, seeds, prompt);
  * signals_for_item(): answers + an NLI scorer -> u_txt, u_vis, SE base, SE +T (the paper's Table 6 cells);
  * labels(): LAVE label (primary) + two sensitivity labels;
  * analyze(): AUROCs, paired bootstrap CIs and the pre-declared verdict; writes k06_report.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from nli import build_pair_inputs
from signals import (PRIMARY_CLUSTER_CONFIG, _vqa_norm, auroc_gate, normalize_answer, realize_signal, se_strict,
                     vqa_accuracy)

# ---------------------------------------------------------------- pre-declared constants (do not change after a run)
SMOKE = range(500, 505)                 # dev items: fp16 smoke test only (never analysed)
ITEMS = range(600, 1145)                # untouched holdout
M, TEMP, SIGMA, MAX_NEW_TOKENS, SEED = 10, 1.0, 20, 32, 20261027
B, BOOT_SEED = 10000, 20261018
LAVE_CORRECT = 0.5                      # correct iff LAVE score >= 0.5
VSE_MIN, NOISE_MIN = 0.753, 0.03        # verdict thresholds (paper 0.783 - 0.03; paper noise gain +0.059)
MIN_ITEMS = 300                         # below this the run is incomplete
GEN_TIME_GUARD_H = 9.5                  # stop generating after this many hours and analyse what is done
PAPER = {"se_base": 0.702, "se_t": 0.761, "proto_base": 0.711, "vse": 0.783}

SIGNALS = {"se_base": "SE base (clean samples)", "se_t": "SE +T (noisy samples)",
           "proto_base": "ProtoSem base (clean, our u_txt)", "vse": "VSE (noisy, our u_vis)"}


# ---------------------------------------------------------------- signals
def _one_set(answers, question, scorer, entail_idx):
    """answers -> (VSE-style dispersion, strict SE). `scorer(pairs, U)` returns UxUx3 NLI logits."""
    variant = PRIMARY_CLUSTER_CONFIG.question_variant
    uniq, pairs = build_pair_inputs(list(answers), question, variant)
    logits = scorer(pairs, len(uniq))
    index = {u: i for i, u in enumerate(uniq)}
    idxmap = [index.get(normalize_answer(a), -1) for a in answers]
    sig = realize_signal(list(answers), idxmap, logits, variant, PRIMARY_CLUSTER_CONFIG, entail_idx)
    se = se_strict(list(answers), idxmap, logits, entail_idx, PRIMARY_CLUSTER_CONFIG.min_valid)
    return float(sig["u"]), float(se), len(uniq)


def signals_for_item(rec, scorer, entail_idx):
    """rec: question, clean_sampled[M], noisy_sampled[M]. Returns the four Table-6 signals + distinct counts."""
    u_txt, se_txt, n_txt = _one_set(rec["clean_sampled"], rec["question"], scorer, entail_idx)
    u_vis, se_vis, n_vis = _one_set(rec["noisy_sampled"], rec["question"], scorer, entail_idx)
    return {"item": rec["item"], "proto_base": u_txt, "se_base": se_txt, "vse": u_vis, "se_t": se_vis,
            "uniq_clean": n_txt, "uniq_noisy": n_vis}


# ---------------------------------------------------------------- labels
def contains_ref(answer, refs):
    a = f" {_vqa_norm(answer)} "
    return any(f" {_vqa_norm(r)} " in a for r in refs if _vqa_norm(r))


def labels(a0, refs, lave_score):
    """Primary: LAVE (wrong iff score < 0.5). Sensitivity: VQA accuracy < 0.5; no reference contained in a0."""
    return {"error": int(lave_score < LAVE_CORRECT), "lave_score": float(lave_score),
            "error_vqa": int(vqa_accuracy(a0, refs) < 0.5), "error_contains": int(not contains_ref(a0, refs))}


# ---------------------------------------------------------------- analysis + verdict
def _finite_rows(rows, cols):
    return [r for r in rows if all(isinstance(r[c], (int, float)) and math.isfinite(r[c]) for c in cols)]


def _auroc_only(scores, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, scores))


def verdict(auc, d_vse_se, d_noise, n_used, n_target):
    if n_used < MIN_ITEMS:
        return "INCOMPLETE", f"only {n_used} usable items (< {MIN_ITEMS}); repeat the run"
    if auc["vse"] >= VSE_MIN and auc["vse"] > auc["se_base"]:
        return "REPLICATES", f"AUROC(VSE) {auc['vse']:.3f} >= {VSE_MIN} and > SE base {auc['se_base']:.3f}"
    if d_noise >= NOISE_MIN:
        return "PARTIAL", (f"noise raises SE by {d_noise:+.3f} (>= {NOISE_MIN}), but VSE {auc['vse']:.3f} misses the "
                           f"full rule (>= {VSE_MIN} and > SE base {auc['se_base']:.3f})")
    return "DOES_NOT_REPLICATE", (f"AUROC(VSE) {auc['vse']:.3f} (needs >= {VSE_MIN} and > SE base "
                                  f"{auc['se_base']:.3f}); noise effect on SE {d_noise:+.3f} (needs >= {NOISE_MIN})")


def analyze(rows, meta=None, out_dir=None, b=B):
    """rows: dicts with the four signals, error labels, uniq counts. Returns the report dict (and writes it)."""
    cols = list(SIGNALS)
    use = _finite_rows(rows, cols)
    n_target = len(ITEMS)
    rep = {"n_rows": len(rows), "n_used": len(use), "n_target": n_target, "meta": meta or {},
           "rules": {"vse_min": VSE_MIN, "noise_min": NOISE_MIN, "min_items": MIN_ITEMS, "paper": PAPER}}
    if len(use) < 2 or len({r["error"] for r in use}) < 2:
        rep["verdict"], rep["reason"] = "INVALID", "fewer than 2 usable items or one label class only"
        _write(rep, out_dir)
        return rep
    y = [r["error"] for r in use]
    rep["error_rate"] = sum(y) / len(y)
    auc = {c: _auroc_only([r[c] for r in use], y) for c in cols}
    rep["auroc"] = auc
    cmp = {"vse_vs_se_base": ("vse", "se_base"), "se_t_vs_se_base": ("se_t", "se_base"),
           "vse_vs_proto_base": ("vse", "proto_base")}
    rep["paired"] = {}
    for name, (a, c) in cmp.items():
        g = auroc_gate([r[a] for r in use], [r[c] for r in use], y, seed=BOOT_SEED, n_boot=b)
        rep["paired"][name] = {"delta": g["delta"], "ci95": [g["ci_lo"], g["ci_hi"]]}
    rep["sensitivity_labels"] = {}
    for lab in ("error_vqa", "error_contains"):
        ys = [r[lab] for r in use]
        rep["sensitivity_labels"][lab] = (
            {"error_rate": sum(ys) / len(ys), **{c: _auroc_only([r[c] for r in use], ys) for c in cols}}
            if len(set(ys)) == 2 else {"error_rate": sum(ys) / len(ys), "note": "one class only"})
    rep["descriptive"] = {"uniq_clean": float(np.mean([r["uniq_clean"] for r in use])),
                          "uniq_noisy": float(np.mean([r["uniq_noisy"] for r in use]))}
    d_vse = rep["paired"]["vse_vs_se_base"]["delta"]
    d_noise = rep["paired"]["se_t_vs_se_base"]["delta"]
    rep["verdict"], rep["reason"] = verdict(auc, d_vse, d_noise, len(use), n_target)
    _write(rep, out_dir)
    return rep


def report_md(rep):
    lines = [f"# K06 VSE replication report", "",
             f"Items used: {rep['n_used']} of {rep['n_rows']} generated (target {rep['n_target']}).", ""]
    if "auroc" in rep:
        lines += [f"Error rate (LAVE, primary): {rep['error_rate']:.3f}", "",
                  "| Signal | Paper (Qwen2.5-VL, Table 6) | K06 |", "|---|---|---|"]
        for c, name in SIGNALS.items():
            lines.append(f"| {name} | {PAPER[c]:.3f} | {rep['auroc'][c]:.3f} |")
        lines += ["", "| Paired comparison | Delta | 95% CI |", "|---|---|---|"]
        for k, v in rep["paired"].items():
            lines.append(f"| {k} | {v['delta']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |")
        lines += ["", f"Distinct answers per 10: clean {rep['descriptive']['uniq_clean']:.2f}, "
                      f"noisy {rep['descriptive']['uniq_noisy']:.2f}", "",
                  "Sensitivity labels (not used for the verdict):", ""]
        for lab, v in rep["sensitivity_labels"].items():
            vals = ", ".join(f"{c} {v[c]:.3f}" for c in SIGNALS if c in v)
            lines.append(f"- {lab}: error rate {v['error_rate']:.3f}; {vals or v.get('note', '')}")
    lines += ["", f"**Verdict: {rep['verdict']}** — {rep['reason']}", "",
              "Rules (pre-declared): REPLICATES if AUROC(VSE) >= 0.753 and > SE base; PARTIAL if SE +T - SE base "
              ">= +0.03; otherwise DOES_NOT_REPLICATE; INCOMPLETE below 300 items."]
    if rep.get("meta"):
        lines += ["", "Run: " + json.dumps(rep["meta"])]
    return "\n".join(lines) + "\n"


def _write(rep, out_dir):
    if out_dir is None:
        return
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out / "k06_report.json", "w"), indent=1)
    (out / "k06_report.md").write_text(report_md(rep), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", required=True, help="k06_rows.jsonl (signals + labels per item)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(a.rows)]
    t0 = time.time()
    rep = analyze(rows, out_dir=a.out_dir)
    print(report_md(rep))
    print(f"K06_ANALYZE_OK {rep['verdict']} ({time.time() - t0:.0f}s)")
    return rep


if __name__ == "__main__":
    main()
