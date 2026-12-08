"""K05 σ diagnostic (descriptive only, dev items only): does Gaussian pixel noise change Qwen2.5-VL's answers?

Pre-declared in docs/K05_sigma_diagnostic_PREDECLARATION.md (2026-10-26, before any K05 run).

Why: in K01_r3 (VSE Algorithm 1, σ = 20) the "visual" answers were as diverse as plain text-only sampling (mean
distinct answers 5.04 vs 5.00) and the gate failed again. Hypothesis: σ = 20 barely changes Qwen's answers, so the
visual signal is mostly sampling noise. This script measures that directly, without NLI, AUROC or the gate.

Per item (dev items 500-599 of the beebojr/aokvqa-val copy; items 0-499 = the Week-1 pilot, 600-1144 = untouched
holdout reserved for any future confirmatory test):
  * a0 = greedy answer on the clean image; M greedy answers on M clean copies = batch-numerics control (expect 0 flips)
  * M sampled answers (T = 1.0) on the clean image                                 = text-only sampling baseline
  * for each σ: M independent noisy views; on each view one greedy and one sampled answer
  * one greedy answer on a uniform grey image                                       = "no visual information" control
Measures: greedy flip rate (answer differs from a0 = pure effect of the noise), distinct sampled answers vs the clean
baseline (paired bootstrap CI), share of sampled answers equal to a0, VQA accuracy of greedy answers on noisy views.
Answers are compared after the official VQA normalization (signals._vqa_norm).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from signals import _vqa_norm, vqa_accuracy

SIGMAS = (10, 20, 40, 80)
M, TEMP, MAX_NEW_TOKENS, SEED = 10, 1.0, 8, 20261026
DEV, PILOT, HOLDOUT = range(500, 600), range(0, 500), range(600, 1145)
B, BOOT_SEED = 10000, 20261018
FLIP_WEAK, FLIP_STRONG, ACC_KEEP = 0.10, 0.20, 0.80          # pre-declared reading thresholds (§3 of the pre-decl.)


def _uniq(xs):
    return len({_vqa_norm(x) for x in xs if _vqa_norm(x)})


def item_stats(rec: dict) -> dict:
    """rec: a0, clean_greedy[M], clean_sampled[M], greedy{σ: [M]}, sampled{σ: [M]}, grey, refs."""
    a0 = _vqa_norm(rec["a0"])
    out = {"item": rec["item"], "acc_clean": vqa_accuracy(rec["a0"], rec["refs"]),
           "batch_flip": sum(_vqa_norm(g) != a0 for g in rec["clean_greedy"]) / len(rec["clean_greedy"]),
           "uniq_0": _uniq(rec["clean_sampled"]),
           "share_a0_0": sum(_vqa_norm(x) == a0 for x in rec["clean_sampled"]) / len(rec["clean_sampled"]),
           "grey_flip": float(_vqa_norm(rec["grey"]) != a0), "grey_acc": vqa_accuracy(rec["grey"], rec["refs"])}
    for s in SIGMAS:
        g, x = rec["greedy"][str(s)], rec["sampled"][str(s)]
        out[f"flip_{s}"] = sum(_vqa_norm(v) != a0 for v in g) / len(g)
        out[f"uniq_{s}"] = _uniq(x)
        out[f"share_a0_{s}"] = sum(_vqa_norm(v) == a0 for v in x) / len(x)
        out[f"acc_greedy_{s}"] = sum(vqa_accuracy(v, rec["refs"]) for v in g) / len(g)
    return out


def _mean(xs):
    return sum(xs) / len(xs)


def _boot_ci(vals, b=B, seed=BOOT_SEED):
    rng = random.Random(seed); n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return [means[int(0.025 * b)], means[int(0.975 * b) - 1]]


def summarize(stats: list[dict]) -> dict:
    s = {"n_items": len(stats), "acc_clean": _mean([r["acc_clean"] for r in stats]),
         "batch_flip": _mean([r["batch_flip"] for r in stats]), "uniq_0": _mean([r["uniq_0"] for r in stats]),
         "share_a0_0": _mean([r["share_a0_0"] for r in stats]),
         "grey_flip": _mean([r["grey_flip"] for r in stats]), "grey_acc": _mean([r["grey_acc"] for r in stats]),
         "sigma": {}}
    for sg in SIGMAS:
        d_uniq = [r[f"uniq_{sg}"] - r["uniq_0"] for r in stats]
        d_acc = [r[f"acc_greedy_{sg}"] - r["acc_clean"] for r in stats]
        s["sigma"][str(sg)] = {
            "flip": _mean([r[f"flip_{sg}"] for r in stats]), "flip_ci95": _boot_ci([r[f"flip_{sg}"] for r in stats]),
            "uniq": _mean([r[f"uniq_{sg}"] for r in stats]), "d_uniq": _mean(d_uniq), "d_uniq_ci95": _boot_ci(d_uniq),
            "share_a0": _mean([r[f"share_a0_{sg}"] for r in stats]),
            "acc_greedy": _mean([r[f"acc_greedy_{sg}"] for r in stats]), "d_acc": _mean(d_acc),
            "d_acc_ci95": _boot_ci(d_acc)}
    return s


def verdicts(s: dict) -> dict:
    """The pre-declared reading rules (pre-declaration §3). Descriptive: none of them is a test of the thesis claim."""
    s20 = s["sigma"]["20"]
    weak = s20["flip"] < FLIP_WEAK and s20["d_uniq_ci95"][0] <= 0 <= s20["d_uniq_ci95"][1]
    cand = [sg for sg in SIGMAS
            if s["sigma"][str(sg)]["flip"] >= FLIP_STRONG and s["sigma"][str(sg)]["acc_greedy"] >= ACC_KEEP * s["acc_clean"]]
    return {"H_r3_sigma20_adds_little_beyond_sampling": weak,
            "sigma_star_proposal": min(cand) if cand else None,
            "batch_control_ok": s["batch_flip"] <= 0.02,
            "rules": {"H_r3": f"flip(20) < {FLIP_WEAK} and the 95% CI of d_uniq(20) contains 0",
                      "sigma_star": f"smallest σ with flip >= {FLIP_STRONG} and greedy accuracy >= {ACC_KEEP} x clean accuracy",
                      "batch_control": "greedy answers on identical clean copies differ from a0 in <= 2% of cases"}}


def to_markdown(s: dict, v: dict) -> str:
    L = ["# K05 σ diagnostic - descriptive, dev items only (not a test of the thesis claim)", "",
         f"Items: {s['n_items']} (dev 500-599) | clean VQA accuracy {s['acc_clean']:.3f} | "
         f"batch control (clean copies) flip {s['batch_flip']:.3f} | clean sampled: distinct answers {s['uniq_0']:.2f}, "
         f"share = a0 {s['share_a0_0']:.3f}", "",
         "| σ | greedy flip rate [95% CI] | distinct sampled answers | Δ vs clean [95% CI] | share = a0 | greedy accuracy | Δ accuracy [95% CI] |",
         "|---|---|---|---|---|---|---|",
         f"| 0 (clean) | 0 (by definition) | {s['uniq_0']:.2f} | — | {s['share_a0_0']:.3f} | {s['acc_clean']:.3f} | — |"]
    for sg in SIGMAS:
        r = s["sigma"][str(sg)]
        L.append(f"| {sg} | {r['flip']:.3f} [{r['flip_ci95'][0]:.3f}, {r['flip_ci95'][1]:.3f}] | {r['uniq']:.2f} | "
                 f"{r['d_uniq']:+.2f} [{r['d_uniq_ci95'][0]:+.2f}, {r['d_uniq_ci95'][1]:+.2f}] | {r['share_a0']:.3f} | "
                 f"{r['acc_greedy']:.3f} | {r['d_acc']:+.3f} [{r['d_acc_ci95'][0]:+.3f}, {r['d_acc_ci95'][1]:+.3f}] |")
    L += [f"| grey image | {s['grey_flip']:.3f} | — | — | — | {s['grey_acc']:.3f} | — |", "",
          "## Pre-declared readings", "",
          f"- H_r3 (σ = 20 adds little beyond sampling): **{'supported' if v['H_r3_sigma20_adds_little_beyond_sampling'] else 'not supported'}**"
          f" - rule: {v['rules']['H_r3']}",
          f"- σ* proposal for a future pre-registered test: **{v['sigma_star_proposal']}** - rule: {v['rules']['sigma_star']}"
          " (a proposal for the supervisor, never applied automatically)",
          f"- Batch control: **{'ok' if v['batch_control_ok'] else 'FAILED - flips may be numerical noise'}** - {v['rules']['batch_control']}",
          "", "Holdout items 600-1144 were not touched."]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="JSONL, one record per item")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in open(a.answers, encoding="utf-8") if l.strip()]
    items = [r["item"] for r in recs]
    assert sorted(items) == list(DEV), "K05 must run on exactly the dev items 500-599"
    assert not set(items) & set(HOLDOUT) and not set(items) & set(PILOT)
    stats = [item_stats(r) for r in recs]
    s = summarize(stats); v = verdicts(s)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": s, "verdicts": v, "per_item": stats}, open(out / "k05_summary.json", "w"), indent=2)
    md = to_markdown(s, v); (out / "k05_report.md").write_text(md, encoding="utf-8")
    print(md)
    return s, v


if __name__ == "__main__":
    main()
