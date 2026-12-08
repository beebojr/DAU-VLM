"""Run the pre-declared decision experiments (docs/DECISION_PILOT_PREDECLARATION.md, frozen 28 Oct 2026).

  python code/run_decision.py d01 <out_dir>
      D01: items 0-499, K01 caches, VQA labels (data/cache/...).
  python code/run_decision.py d02 <out_dir> <k06b_outputs_dir> <k07_outputs_dir> [--tag D02]
      D02 (7B, K06b + K07) or, with --tag D03 and the K08 folder twice, D03 (3B). LAVE labels.
  python code/run_decision.py d04 <out_dir> <k08_outputs_dir> <k06b_outputs_dir>
      D04: 3B -> 7B escalation.

Writes <tag>_report.md, <tag>_report.json and <tag>_examples.csv (every Part-B question with its outcome).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
from signals import _vqa_norm, vqa_accuracy  # noqa: E402

ROOT = HERE.parent
SIG4 = ["s1_wordconf", "s2_selfcheck", "s3_se_clean", "s4_vse_noisy"]
SIG5 = SIG4 + ["s5_u_txt"]


def retry_info(samples, m, min_agree):
    rep, cnt, ok = D.majority(samples, _vqa_norm, m=m, min_agree=min_agree)
    return rep, cnt, ok


# ----------------------------------------------------------------------------- loaders
def load_d01(uvis="r2"):
    import pandas as pd
    inf = pd.read_parquet(ROOT / "data/cache/k01r3/inference_cache_K01_r3.parquet").sort_values("item_id")
    sig = pd.read_parquet(ROOT / ("data/cache/signals_K01.parquet" if uvis == "r2"
                                  else "data/cache/k01r3/signals_K01.parquet")).sort_values("item_id")
    assert list(inf.item_id) == list(sig.item_id) == list(range(500))
    refs = [list(r) for r in inf.refs]
    acc = np.array([vqa_accuracy(a, r) for a, r in zip(inf.a0, refs)])
    assert (np.asarray(sig.error) == (acc < 0.5)).all(), "label rule differs from the K01 signals file"
    out = {}
    for m, k in ((10, 5), (5, 3)):
        reps = [retry_info(list(s), m, k) for s in inf.answers_txt]
        out[m] = (np.array([vqa_accuracy(r[0], rf) >= 0.5 for r, rf in zip(reps, refs)]),
                  np.array([r[2] for r in reps]), [r[0] for r in reps])
    signals = {"s1_wordconf": -inf.mean_logp.to_numpy(float), "s2_selfcheck": 1 - inf.p_yes.to_numpy(float),
               "s3_se_clean": sig.se_strict_txt.to_numpy(float), "s4_vse_noisy": sig.u_vis.to_numpy(float),
               "s5_u_txt": sig.u_txt.to_numpy(float)}
    extra = {"question": list(inf.question), "a0": list(inf.a0), "refs": refs}
    return signals, ~np.asarray(sig.error, bool), out, extra, list(inf.item_id)


def load_run(d):
    """A K06b-style output folder: <x>_answers.jsonl + k06_rows.jsonl, keyed by item."""
    d = Path(d)
    files = sorted(d.glob("*_answers.jsonl"))
    assert len(files) == 1, files
    ans = {r["item"]: r for r in map(json.loads, open(files[0]))}
    rows = {r["item"]: r for r in map(json.loads, open(d / "k06_rows.jsonl"))}
    return ans, rows


def load_d02(k06b_dir, k07_dir, labels="lave"):
    k06b_dir, k07_dir = Path(k06b_dir), Path(k07_dir)
    ans, rows = load_run(k06b_dir)
    ext = {r["item"]: r for r in map(json.loads, open(k07_dir / "decision_extras.jsonl"))}
    rj = {(r["item"], r["answer"]): r["score"] for r in json.load(open(k07_dir / "retry_judge.json"))}
    items = sorted(ans)
    assert items == sorted(rows) == sorted(ext), "K06b answers, rows and K07 extras cover different items"
    for i in items:
        assert ext[i]["a0"] == ans[i]["a0"], f"K07 scored a different a0 for item {i}"
    if labels == "lave":
        right_a0 = np.array([rows[i]["error"] == 0 for i in items])
    else:
        right_a0 = np.array([vqa_accuracy(ans[i]["a0"], ans[i]["refs"]) >= 0.5 for i in items])
    out = {}
    for m, k in ((10, 5), (5, 3)):
        reps = [retry_info(ans[i]["clean_sampled"], m, k) for i in items]
        if labels == "lave":
            rr = np.array([rj[(i, r[0])] >= 0.5 if r[0] else False for i, r in zip(items, reps)])
        else:
            rr = np.array([vqa_accuracy(r[0], ans[i]["refs"]) >= 0.5 for i, r in zip(items, reps)])
        out[m] = (rr, np.array([r[2] for r in reps]), [r[0] for r in reps])
    signals = {"s1_wordconf": -np.array([ext[i]["mean_logp"] for i in items], float),
               "s2_selfcheck": 1 - np.array([ext[i]["p_yes"] for i in items], float),
               "s3_se_clean": np.array([rows[i]["se_base"] for i in items], float),
               "s4_vse_noisy": np.array([rows[i]["vse"] for i in items], float),
               "s5_u_txt": np.array([rows[i]["proto_base"] for i in items], float)}
    extra = {"question": [ans[i]["question"] for i in items], "a0": [ans[i]["a0"] for i in items],
             "refs": [ans[i]["refs"] for i in items],
             "regen_mismatch": int(sum(not ext[i]["regen_match"] for i in items))}
    return signals, right_a0, out, extra, items


def load_d04(k08_dir, k06b_dir):
    """D04: 3B signals and a0 (K08); the 'try again' answer is the 7B's greedy a0 (K06b), given if the 7B's vote holds."""
    s3, ra3, _, ex3, it3 = load_d02(k08_dir, k08_dir, "lave")
    ans7, rows7 = load_run(k06b_dir)
    assert it3 == sorted(ans7), "3B and 7B runs cover different items"
    for i, q in zip(it3, ex3["question"]):
        assert ans7[i]["question"] == q
    right7 = np.array([rows7[i]["error"] == 0 for i in it3])
    ok7 = np.array([D.majority(ans7[i]["clean_sampled"], _vqa_norm, 10, 5)[2] for i in it3])
    retry = {10: (right7, ok7, [ans7[i]["a0"] for i in it3])}
    ex3["right_7b"] = right7
    return s3, ra3, retry, ex3, it3


def make(signals, right_a0, retry, items, m=10, meta=None):
    rr, ok, _ = retry[m]
    return D.Data(items=items, signals=signals, right_a0=right_a0, right_retry=rr, retry_ok=ok, meta=meta or {})


# ----------------------------------------------------------------------------- experiment bundle
def run_all(tag, signals, right_a0, retry, extra, items, out_dir, secondary_variants=None, b=D.B):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    main = make(signals, right_a0, retry, items, 10, {"tag": tag, "regen_mismatch": extra.get("regen_mismatch")})
    ev = D.evaluate(main, SIG4, D.PRIMARY_TARGET, b=b)
    res = {"primary": ev, "secondary": {}}
    md = [f"# {tag}: answer / try again / abstain (pre-declared, frozen 28 Oct 2026)", "",
          D.report_md(f"{tag} primary: signals s1-s4, risk target 0.20, vote over 10 samples", ev)]
    sec = res["secondary"]
    for t in (0.10, 0.30):
        sec[f"target_{t:.2f}"] = D.evaluate(main, SIG4, t, b=b)
        md.append(D.report_md(f"{tag} secondary (a): risk target {t:.2f}", sec[f"target_{t:.2f}"]))
    sec["vote_5"] = D.evaluate(make(signals, right_a0, retry, items, 5), SIG4, D.PRIMARY_TARGET, b=b)
    md.append(D.report_md(f"{tag} secondary (b): vote over the first 5 samples (>= 3 agree)", sec["vote_5"]))
    sec["with_u_txt"] = D.evaluate(main, SIG5, D.PRIMARY_TARGET, b=b)
    md.append(D.report_md(f"{tag} secondary (c): U with u_txt as a fifth signal (added after K06b)", sec["with_u_txt"]))
    rs = D.repeated_splits(main, SIG4)
    sec["repeated_splits"] = {k: v for k, v in rs.items() if k != "rows"}
    md += [f"## {tag} secondary (d): 200 random splits (seeds 1-200), primary settings", "",
           f"Phi_1(P3) - Phi_1(P1): mean {rs['d31_mean']:+.3f}, middle 95% of splits [{rs['d31_p2_5']:+.3f}, "
           f"{rs['d31_p97_5']:+.3f}], positive in {rs['d31_share_positive']:.0%} of splits. "
           f"Phi_1(P3) - Phi_1(P2): mean {rs['d32_mean']:+.3f}, positive in {rs['d32_share_positive']:.0%}. "
           f"Phi_1(P3) - Phi_1(P2m, same coverage): mean {rs['d3m_mean']:+.3f}, middle 95% [{rs['d3m_p2_5']:+.3f}, "
           f"{rs['d3m_p97_5']:+.3f}], positive in {rs['d3m_share_positive']:.0%}.", ""]
    for name, (title, variant) in (secondary_variants or {}).items():
        dv = make(*variant, 10)
        if dv.wrong.all() or not dv.wrong.any():   # e.g. a label rule under which every answer is right
            sec[name] = {"skipped": "one class only"}
            md.append(f"## {tag} secondary {title}\n\nSkipped: every answer has the same label under this rule.\n")
            continue
        sec[name] = D.evaluate(dv, SIG4, D.PRIMARY_TARGET, b=b)
        md.append(D.report_md(f"{tag} secondary {title}", sec[name]))
    md.append(_summary(tag, ev))
    D.dump(res, out_dir / f"{tag}_report.json")
    (out_dir / f"{tag}_report.md").write_text("\n".join(md) + "\n")
    _examples(out_dir / f"{tag}_examples.csv", main, ev, retry[10][2], extra)
    import decision_figures as F
    F.plot(D.run_once(main, SIG4), main, ev, out_dir / f"{tag}_risk_coverage.png",
           f"{tag}: risk vs coverage on the test half ({ev['n_B']} questions)")
    return res, "\n".join(md)


def _summary(tag, ev):
    return (f"## {tag} verdicts (primary)\n\n- D-H1 combining helps: **{ev['D_H1']['verdict']}**\n"
            f"- D-H2 three outcomes beat one cutoff: **{ev['D_H2']['verdict']}**\n"
            f"- D-H2b three outcomes beat answering the same number with a0: **{ev['D_H2b']['verdict']}**\n"
            f"- D-H3 trying again fixes answers: **{ev['D_H3']['verdict']}**\n")


def _examples(path, d, ev, reps, extra):
    r = D.run_once(d, SIG4, D.PRIMARY_TARGET, D.SPLIT_SEED)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "question", "a0", "a0_right", "retry_answer", "retry_right", "vote_ok", "U",
                    "P3_action", "P1_action", "refs"])
        for k, j in enumerate(r["B"]):
            w.writerow([d.items[j], extra["question"][j], extra["a0"][j], bool(d.right_a0[j]), reps[j],
                        bool(d.right_retry[j]), bool(d.retry_ok[j]), f"{r['U_B'][k]:.4f}",
                        r["actions"]["P3_three_way"][k], r["actions"]["P1_best_single"][k],
                        "; ".join(map(str, extra["refs"][j]))])


def run_d04(signals, right_a0, retry, extra, items, out_dir, b=D.B):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    d = make(signals, right_a0, retry, items, 10, {"tag": "D04"})
    ev = D.evaluate(d, SIG4, D.PRIMARY_TARGET, b=b)
    r7 = extra["right_7b"]
    Bt = D.run_once(d, SIG4)["B"]
    ref = {"7B_always_answer_partB": D.summarise(np.where(r7[Bt], 1.0, -1.0)),
           "3B_always_answer_partB": D.summarise(np.where(right_a0[Bt], 1.0, -1.0)),
           "share_sent_to_7B_partB": ev["D_H3"]["in_band"] / ev["n_B"]}
    res = {"primary": ev, "reference": ref, "secondary": {}}
    md = ["# D04: 3B answers, unsure questions go to the 7B, otherwise abstain (pre-declared 28 Oct 2026)", "",
          D.report_md("D04 primary: the 3B model's s1-s4, risk target 0.20; 'try again' = ask the 7B", ev),
          f"Reference on Part B: 7B answering everything Phi_1 {ref['7B_always_answer_partB']['phi1']:+.3f} "
          f"(risk {ref['7B_always_answer_partB']['risk']:.3f}); 3B answering everything Phi_1 "
          f"{ref['3B_always_answer_partB']['phi1']:+.3f}; share of questions sent to the 7B "
          f"{ref['share_sent_to_7B_partB']:.1%}.", ""]
    for t in (0.10, 0.30):
        res["secondary"][f"target_{t:.2f}"] = D.evaluate(d, SIG4, t, b=b)
        md.append(D.report_md(f"D04 secondary (a): risk target {t:.2f}", res["secondary"][f"target_{t:.2f}"]))
    rs = D.repeated_splits(d, SIG4)
    res["secondary"]["repeated_splits"] = {k: v for k, v in rs.items() if k != "rows"}
    md += ["## D04 secondary (d): 200 random splits", "",
           f"Phi_1(P3) - Phi_1(P2m, same coverage): mean {rs['d3m_mean']:+.3f}, middle 95% [{rs['d3m_p2_5']:+.3f}, "
           f"{rs['d3m_p97_5']:+.3f}], positive in {rs['d3m_share_positive']:.0%}.", "", _summary("D04", ev)]
    D.dump(res, out_dir / "D04_report.json")
    (out_dir / "D04_report.md").write_text("\n".join(md) + "\n")
    _examples(out_dir / "D04_examples.csv", d, ev, retry[10][2], extra)
    import decision_figures as F
    F.plot(D.run_once(d, SIG4), d, ev, out_dir / "D04_risk_coverage.png",
           f"D04 (3B, unsure -> 7B): risk vs coverage on the test half ({ev['n_B']} questions)")
    return res, "\n".join(md)


def main(argv):
    cmd, out = argv[0], argv[1]
    if cmd == "d01":
        s, ra0, rt, ex, it = load_d01("r2")
        s3, ra03, rt3, _, it3 = load_d01("r3")
        _, md = run_all("D01", s, ra0, rt, ex, it, out,
                        {"r3_uvis": ("(e): u_vis from K01_r3 (fresh noisy view per answer)", (s3, ra03, rt3, it3))})
    elif cmd == "d04":
        _, md = run_d04(*load_d04(argv[2], argv[3]), out)
    else:
        tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "D02"
        s, ra0, rt, ex, it = load_d02(argv[2], argv[3], "lave")
        sv, rav, rtv, _, itv = load_d02(argv[2], argv[3], "vqa")
        _, md = run_all(tag, s, ra0, rt, ex, it, out,
                        {"vqa_labels": ("(f): VQA-accuracy labels instead of LAVE", (sv, rav, rtv, itv))})
    print(md)
    print("DECISION_OK")


if __name__ == "__main__":
    main(sys.argv[1:])
