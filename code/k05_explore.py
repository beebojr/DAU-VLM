"""K05 exploratory AUROC (NOT pre-declared; used for no decision).

Reproduces `data/cache/k05/k05_exploratory_auroc.md`. Question asked after the K05 run, for the 27 Oct meeting:
does the greedy flip rate under noise track Qwen's errors better than plain sampling disagreement?

The K05 decision log rejected AUROC on the 100 dev items ("very noisy, tempting to select on it"). This script exists
so the numbers quoted in the docs are reproducible, not to choose a σ or a signal. Do not use it for selection.

Label: error = VQA accuracy of a0 < 0.5 (same rule as the Week-1 gate).
Reference signal: 1 - share of clean sampled answers equal to a0 ("sampling disagreement").
CI: paired bootstrap of AUROC(signal) - AUROC(reference); 2,000 resamples, seed 20261018, resamples where the
label has a single class are skipped.

Usage: python k05_explore.py --answers data/cache/k05/k05_answers.jsonl [--out data/cache/k05/k05_exploratory_auroc.json]
"""
from __future__ import annotations

import argparse
import json
import random

import sigma_diag as SD

N_BOOT, SEED = 2000, 20261018
REFERENCE = "1 - share of clean samples = a0"


def auroc(scores, labels) -> float:
    """P(score of a random positive > score of a random negative), ties count 1/2 (Mann-Whitney)."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def signals_from_stats(stats: list[dict]) -> dict[str, list[float]]:
    return {
        REFERENCE: [1 - r["share_a0_0"] for r in stats],
        "distinct clean sampled answers": [r["uniq_0"] for r in stats],
        "greedy flip rate σ=10": [r["flip_10"] for r in stats],
        "greedy flip rate σ=20": [r["flip_20"] for r in stats],
        "greedy flip rate σ=40": [r["flip_40"] for r in stats],
        "distinct sampled answers σ=20": [r["uniq_20"] for r in stats],
        "1 - share of σ=20 samples = a0": [1 - r["share_a0_20"] for r in stats],
    }


def paired_ci(sig, ref, labels, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed); n = len(labels)
    idx = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]
    d = []
    for I in idx:
        y = [labels[i] for i in I]
        if 0 < sum(y) < n:
            d.append(auroc([sig[i] for i in I], y) - auroc([ref[i] for i in I], y))
    d.sort()
    k = len(d)
    return d[int(0.025 * k)], d[int(0.975 * k) - 1]


def explore(recs: list[dict], n_boot=N_BOOT) -> dict:
    stats = [SD.item_stats(r) for r in recs]
    labels = [int(r["acc_clean"] < 0.5) for r in stats]
    sig = signals_from_stats(stats)
    out = {"n_items": len(stats), "n_errors": sum(labels), "n_boot": n_boot, "seed": SEED,
           "status": "exploratory, not pre-declared, used for no decision", "rows": {}}
    for name, v in sig.items():
        row = {"auroc": auroc(v, labels)}
        if name != REFERENCE:
            row["delta_ci"] = list(paired_ci(v, sig[REFERENCE], labels, n_boot))
        out["rows"][name] = row
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in open(a.answers, encoding="utf-8") if l.strip()]
    assert sorted(r["item"] for r in recs) == list(SD.DEV), "dev items 500-599 only"
    res = explore(recs)
    print(f"n={res['n_items']} errors={res['n_errors']} ({res['status']})")
    for name, row in res["rows"].items():
        ci = row.get("delta_ci")
        print(f"{name:34s} AUROC {row['auroc']:.3f}" + (f"  Δ vs reference [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "  (reference)"))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return res


if __name__ == "__main__":
    main()
