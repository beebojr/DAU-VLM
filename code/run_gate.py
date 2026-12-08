"""Week-1 gate (signals plan Task 10; spec §7/§9/§10/§12/§20.7). CPU only.

Joins K01_r2 (Qwen2.5-VL answers) with the K04 NLI cache, realizes the per-item signals
(u_txt, u_vis, SE_strict, SE_tau05 for both answer sets), labels a0 correct/wrong, and runs the
pre-registered AUROC comparisons:

  primary        AUROC(u_vis)  vs AUROC(SE_txt)     pass rule: point estimate u_vis > SE_txt (spec §7)
  Table-6 2x2    AUROC(SE_txt) vs AUROC(u_txt)
  ablations      u_vis vs u_txt; u_vis vs SE_vis; sensitivity label acc > 0.0

Outputs (default: data/cache/):
  signals_K01.parquet          one row per item
  signals_K01.sidecar.json     gate summary + provenance (configs, file hashes, input hashes, versions)
  signals_K01.spotcheck.json   ~20 stratified labels to hand-check (spec §7)
  signals_K01.gate_table.md    the comparisons as a readable table + the verdict

Verdict line: PASS / FAIL (primary rule), STOP (> 5% items undefined: no AUROC is computed, spec §10),
INVALID (a label column has one class, so AUROC is undefined). STOP and INVALID exit non-zero.

Usage (from anywhere):  python code/run_gate.py [--nli PATH] [--k01 PATH] [--out-dir DIR]

Differences from the plan listing (Task 10 Step 1), each recorded in the plan's Amendments:
  - wrapped in functions + main() so tests can run it on fixtures (the listing ran at import time);
  - refuses an NLI cache that does not cover exactly the K01_r2 items, or has duplicate item_ids
    (the listing iterated over whatever rows the cache had, so a partial K04 output would have
    produced a gate result on fewer items without saying so); --allow-partial overrides and the
    summary then records the coverage;
  - the sidecar also records the sha256 of both input files and an explicit gate verdict line;
  - undefined_frac = count / n (the listing's 1 - mean gave 0.050000000000000044 at exactly 5%);
  - "valid" means all four signals FINITE (spec §7 wording; the listing's notna() let +/-inf through);
  - on STOP no AUROC is computed (spec §10: investigate first), and per-signal undefined counts are logged;
  - a one-class label set gives INVALID instead of a misleading FAIL (sklearn returns NaN AUROC there).
The signal maths, the item set, the bootstrap and the pass rule are unchanged.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

from signals import (NORMALIZER_VERSION, PRIMARY_CLUSTER_CONFIG, NLIConfig, auroc_gate, canonical_hash,
                     label_spotcheck, realize_signal, se_strict, se_tau05, to_row, vqa_accuracy)

HERE = pathlib.Path(__file__).resolve().parent          # code/ - CWD-independent
CACHE = HERE.parent / "data" / "cache"
# Legacy filename: the cache is built from K01_r2 but keeps the name nli_cache_K01 (rename pending
# the student's approval, handoff §0); both names are accepted via --nli.
DEFAULT_K01 = CACHE / "inference_cache_K01_r2.parquet"
DEFAULT_NLI = CACHE / "nli_cache_K01.parquet"
UNDEFINED_LIMIT = 0.05                                   # spec §7/§10: > 5% undefined -> stop
GATE_COLS = ["u_txt", "u_vis", "se_strict_txt", "se_strict_vis"]   # spec §7 common item set


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_input_sha(item_id, k) -> str:
    """MUST match nli.score_item's `input_sha256` expression: the K01 <-> NLI row-alignment guard."""
    return canonical_hash({"item_id": item_id, "question": k["question"],
                           "answers_txt": list(k["answers_txt"]), "answers_vis": list(k["answers_vis"])})


def load_inputs(k01_path, nli_path, allow_partial=False):
    k01 = pd.read_parquet(k01_path)
    nli = pd.read_parquet(nli_path)
    for name, df in (("K01", k01), ("NLI cache", nli)):
        dup = df["item_id"][df["item_id"].duplicated()].tolist()
        if dup:
            raise ValueError(f"{name} has duplicate item_ids (first: {dup[:5]})")
    k_ids, n_ids = set(k01["item_id"].tolist()), set(nli["item_id"].tolist())
    extra = n_ids - k_ids
    if extra:
        raise ValueError(f"NLI cache has {len(extra)} item_id(s) not in K01 (first: {sorted(extra)[:5]}): wrong input pair")
    missing = k_ids - n_ids
    if missing and not allow_partial:
        raise ValueError(f"NLI cache covers {len(n_ids)}/{len(k_ids)} K01 items ({len(missing)} missing); "
                         "finish K04 or pass --allow-partial (the summary then records the coverage)")
    coverage = {"n_k01": len(k_ids), "n_nli": len(n_ids), "n_missing": len(missing)}
    return k01.set_index("item_id"), nli.set_index("item_id"), coverage


def build_signals(k01, nli, nli_cfg=None, cc=PRIMARY_CLUSTER_CONFIG) -> pd.DataFrame:
    nli_cfg = nli_cfg or NLIConfig()
    expected_nli = nli_cfg.nli_hash()
    cfg_hash = cc.row_hash(expected_nli)
    rows = []
    for item_id, nrow in nli.iterrows():
        k = k01.loc[item_id]
        if nrow["nli_hash"] != expected_nli:
            raise ValueError(f"nli_hash mismatch for {item_id}: cache {nrow['nli_hash']} vs config {expected_nli}")
        if nrow["input_sha256"] != expected_input_sha(item_id, k):
            raise ValueError(f"K01 <-> NLI row misaligned for {item_id} (input_sha256 differs)")
        entail = int(nrow["entail_idx"])
        out = {"item_id": item_id, "cfg_hash": cfg_hash}
        for set_name in ("txt", "vis"):
            c = f"{set_name}_{cc.question_variant}"
            U = int(nrow[f"n_uniq_{c}"])
            logits = np.asarray(nrow[f"logits_{c}"], dtype=np.float32).reshape(U, U, 3)
            answers, idxmap = k[f"answers_{set_name}"], nrow[f"idxmap_{c}"]
            sig = realize_signal(answers, idxmap, logits, cc.question_variant, cc, entail)
            out[f"u_{set_name}"] = sig["u"]
            for k2, v in to_row(sig, cfg_hash).items():
                out[f"row_{set_name}_{k2}"] = v
            out[f"se_strict_{set_name}"] = se_strict(answers, idxmap, logits, entail, cc.min_valid)
            out[f"se_tau05_{set_name}"] = se_tau05(answers, idxmap, logits, entail, cc.min_valid)
        if out["row_txt_cfg_hash"] != out["row_vis_cfg_hash"]:      # spec §9
            raise AssertionError("u_txt/u_vis built under different configs")
        out["acc_a0"] = vqa_accuracy(k["a0"], k["refs"])
        out["error"] = int(out["acc_a0"] < 0.5)          # primary correctness rule (spec §7)
        out["error_sens"] = int(out["acc_a0"] <= 0.0)    # sensitivity rule: correct iff acc > 0.0
        rows.append(out)
    return pd.DataFrame(rows)


def _lib_versions() -> dict:
    import scipy
    import sklearn
    v = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    for name in ("torch", "transformers"):
        try:
            v[name] = __import__(name).__version__
        except Exception:
            v[name] = None
    return v


REPORTS = [  # (summary key, score a, score b, label column, printed label) - spec §7 / §20 item 7
    ("primary_uvis_vs_se_txt", "u_vis", "se_strict_txt", "error", "u_vis vs SE_txt (primary)"),
    ("table6_se_txt_vs_u_txt", "se_strict_txt", "u_txt", "error", "SE_txt vs u_txt (Table-6 2x2)"),
    ("u_vis_vs_u_txt", "u_vis", "u_txt", "error", "u_vis vs u_txt"),
    ("uvis_vs_se_vis", "u_vis", "se_strict_vis", "error", "u_vis vs SE_vis"),
    ("sens_acc_gt0_uvis_vs_se_txt", "u_vis", "se_strict_txt", "error_sens", "u_vis vs SE_txt, label acc > 0"),
]


def gate_summary(sig: pd.DataFrame, n_boot=10000) -> dict:
    # spec §7: the common item set is the items where all four signals are FINITE (notna() would count inf)
    finite = np.isfinite(sig[GATE_COLS].to_numpy(dtype=float))
    valid = pd.Series(finite.all(axis=1), index=sig.index)
    s = sig[valid]
    # count / n, not 1 - mean: 1 - 0.95 = 0.050000000000000044 would trip the "> 5%" stop at exactly 5%
    undefined = float((~valid).sum() / len(valid)) if len(valid) else 1.0
    summary = {
        "n_items": int(len(sig)), "n_valid": int(valid.sum()), "undefined_frac": undefined,
        # which signal is undefined, so a STOP can be investigated (spec §10: log the exclusion count)
        "undefined_by_signal": {c: int((~finite[:, i]).sum()) for i, c in enumerate(GATE_COLS)},
        "error_prevalence": float(s["error"].mean()) if len(s) else float("nan"),
        "error_prevalence_sens": float(s["error_sens"].mean()) if len(s) else float("nan"),
        "route_pos_rate": float(((s["u_vis"] - s["u_txt"]) > 0).mean()) if len(s) else float("nan"),  # zoom share, tau_delta = 0
    }
    if undefined > UNDEFINED_LIMIT:
        # spec §10: stop and investigate BEFORE any AUROC exists, so none is computed or written
        summary["gate_verdict"] = (f"STOP: undefined_frac {undefined:.3f} > {UNDEFINED_LIMIT} (spec §10) - "
                                   f"investigate (undefined_by_signal) before computing AUROCs")
        return summary
    one_class = [y for y in ("error", "error_sens") if s[y].nunique() < 2]
    if one_class:
        # AUROC is undefined with one class (sklearn returns NaN), which would otherwise read as FAIL
        summary["gate_verdict"] = f"INVALID: label column(s) {one_class} have a single class on {len(s)} items - AUROC undefined"
        return summary
    for key, a, b, y, label in REPORTS:
        summary[key] = {"label": label, **auroc_gate(s[a], s[b], s[y], n_boot=n_boot)}
    p = summary["primary_uvis_vs_se_txt"]
    summary["gate_verdict"] = ("PASS" if p["passes"] else "FAIL") + \
        f" (directional, spec §7): AUROC(u_vis)={p['auroc_a']:.3f} vs AUROC(SE_txt)={p['auroc_b']:.3f}, " \
        f"delta {p['delta']:+.3f}, 95% CI [{p['ci_lo']:+.3f}, {p['ci_hi']:+.3f}]"
    return summary


def results_table(summary: dict) -> str:
    """Markdown table of the comparisons (for the journal / the supervisor), written next to the sidecar."""
    lines = [f"Week-1 gate - {summary['n_valid']}/{summary['n_items']} items, error prevalence "
             f"{summary['error_prevalence']:.3f}, undefined {summary['undefined_frac']:.3f}", "",
             "| comparison | AUROC a | AUROC b | delta (a - b) | 95% CI | a > b |", "|---|---|---|---|---|---|"]
    for key, *_ in REPORTS:
        r = summary.get(key)
        if r:
            lines.append(f"| {r['label']} | {r['auroc_a']:.3f} | {r['auroc_b']:.3f} | {r['delta']:+.3f} | "
                         f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {'yes' if r['passes'] else 'no'} |")
    lines += ["", f"Verdict: {summary['gate_verdict']}",
              "Positive class = wrong answer (acc < 0.5); higher score = more uncertain. Only the direction is "
              "comparable to the VSE paper (different correctness label; spec §7 scope caveat)."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k01", default=str(DEFAULT_K01))
    ap.add_argument("--nli", default=str(DEFAULT_NLI))
    ap.add_argument("--out-dir", default=str(CACHE))
    ap.add_argument("--n-boot", type=int, default=10000)        # spec §7: B = 10000 (lower only in tests)
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    nli_cfg, cc = NLIConfig(), PRIMARY_CLUSTER_CONFIG
    k01, nli, coverage = load_inputs(a.k01, a.nli, a.allow_partial)
    sig = build_signals(k01, nli, nli_cfg, cc)
    sig.to_parquet(out / "signals_K01.parquet")
    spot = label_spotcheck(k01.reset_index(), n=20)               # spec §7 hand-check export
    (out / "signals_K01.spotcheck.json").write_text(json.dumps(spot, indent=2))

    t0 = time.time()
    summary = gate_summary(sig, a.n_boot)
    summary["gate_seconds"] = round(time.time() - t0, 1)        # measured runtime of the bootstrap
    summary["coverage"] = coverage
    summary["provenance"] = {
        "nli_config": dataclasses.asdict(nli_cfg), "nli_hash": nli_cfg.nli_hash(),
        "cluster_config": dataclasses.asdict(cc), "cfg_hash": cc.row_hash(nli_cfg.nli_hash()),
        "normalizer_version": NORMALIZER_VERSION, "n_boot": a.n_boot, "bootstrap_seed": 20261018,
        "file_sha256": {f: sha256_file(HERE / f) for f in ("vse.py", "nli.py", "signals.py", "run_gate.py")},
        "input_sha256": {pathlib.Path(a.k01).name: sha256_file(a.k01), pathlib.Path(a.nli).name: sha256_file(a.nli)},
        "library_versions": _lib_versions(),
    }
    (out / "signals_K01.sidecar.json").write_text(json.dumps(summary, indent=2))
    table = results_table(summary)
    (out / "signals_K01.gate_table.md").write_text(table, encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, indent=2))
    print("\n" + table)
    print("GATE:", summary["gate_verdict"])
    if summary["gate_verdict"].startswith(("STOP", "INVALID")):    # not a gate result; outputs kept for debugging
        raise SystemExit(summary["gate_verdict"])
    return summary


if __name__ == "__main__":
    main()
