"""K14 breakdown (descriptive, written 2026-11-15 AFTER the K14 results were known).

  python code/k14_breakdown.py <out_dir> <K12_outputs> <K14_runs_root>

Re-tabulates the saved K14 outcomes per 100 questions so that one table answers: of 100 pictures, how many end
answered right, answered wrong, or held back, and how many new photos were requested. Nothing is fitted and no
rule changes: it calls k14_eval.load and k14_eval.decide_all unchanged. The intervals are paired bootstrap
(B = 10,000, same resamples as K14) and are DESCRIPTIVE, not pre-declared tests.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import k14_eval as K  # noqa: E402

NAMES = {"P0": "Always answer", "P2": "Answer or hold back", "RA": "New photo whenever unsure",
         "RC1": "New photo when picture flagged (detector D1)", "RC1_D2": "New photo when picture flagged (stricter detector D2)"}


def main(argv):
    od = Path(argv[1]); od.mkdir(parents=True, exist_ok=True)
    clean, shown, retake, f1, f2, t, conds, meta = K.load(argv[2], argv[3])
    per = K.decide_all(clean, shown, retake, f1, f2, t, conds)
    n = len(clean[0]); idx = D._boot_idx(n, D.B)
    out = {"n_questions": n, "cutoff": t, "note": "descriptive; written after K14 results were known", "conditions": {}}
    for c in ("clean", *conds):
        rows = {}
        for p in NAMES:
            o, rq = per[c][p]["outcome"], per[c][p]["request"]
            rows[p] = {"right": int((o == 1).sum()), "wrong": int((o == -1).sum()), "held_back": int((o == 0).sum()),
                       "requests": int(np.sum(rq)),
                       "per100": {k: round(100 * v / n, 1) for k, v in
                                  (("right", (o == 1).sum()), ("wrong", (o == -1).sum()), ("held_back", (o == 0).sum()),
                                   ("requests", np.sum(rq)))}}
        # paired differences against always-answer, per 100 questions
        diffs = {}
        o0 = per[c]["P0"]["outcome"]
        for p in ("P2", "RA", "RC1", "RC1_D2"):
            o = per[c][p]["outcome"]
            for what, val in (("right", 1), ("wrong", -1)):
                d = 100 * ((o == val).mean() - (o0 == val).mean())
                v = np.array([100 * ((o[k] == val).mean() - (o0[k] == val).mean()) for k in idx])
                diffs[f"{p}_minus_P0_{what}_per100"] = {"delta": round(float(d), 1),
                                                         "ci95": [round(float(np.percentile(v, 2.5)), 1), round(float(np.percentile(v, 97.5)), 1)]}
        # where RC1's outcomes come from (shown picture vs retake)
        U, Rr = clean if c == "clean" else shown[c]
        Ur, Rrt = clean if c == "clean" else retake[c]
        cw = (U <= t) & ~Rr                      # answered with confidence on the shown picture, but wrong
        o1 = per[c]["RC1"]["outcome"]
        path = {"flagged_D1": int(np.sum(f1[c])), "flagged_D2": int(np.sum(f2[c])),
                "retake_right_if_always_answered": int(np.sum(Rrt)), "shown_right_if_always_answered": int(np.sum(Rr)),
                "shown_confident_but_wrong": int(cw.sum()),
                "of_those_after_retake": {"right": int(np.sum(cw & (o1 == 1))), "wrong": int(np.sum(cw & (o1 == -1))),
                                           "held_back": int(np.sum(cw & (o1 == 0)))}}
        out["conditions"][c] = {"policies": rows, "vs_always_answer": diffs, "rc1_paths": path}
    (od / "K14_breakdown.json").write_text(json.dumps(out, indent=1))
    L = ["# K14 breakdown per 100 questions (descriptive, post hoc)", "",
         f"Written 2026-11-15 from the saved K14 outputs; no rule changed, nothing fitted. {n} unseen questions per condition, cutoff {t:.4f}. "
         "Retakes are simulated (a milder copy of the same damage). Intervals are paired bootstrap, descriptive.", ""]
    for c in ("clean", *conds):
        L += [f"## {c}", "", "| Rule | right | wrong | held back | new photos requested |", "|---|---|---|---|---|"]
        for p, nm in NAMES.items():
            r = out["conditions"][c]["policies"][p]["per100"]
            L.append(f"| {nm} | {r['right']} | {r['wrong']} | {r['held_back']} | {r['requests']} |")
        d = out["conditions"][c]["vs_always_answer"]
        L += ["", "Against always answer (per 100): " + "; ".join(
            f"{NAMES[p]}: right {d[f'{p}_minus_P0_right_per100']['delta']:+.1f} {d[f'{p}_minus_P0_right_per100']['ci95']}, "
            f"wrong {d[f'{p}_minus_P0_wrong_per100']['delta']:+.1f} {d[f'{p}_minus_P0_wrong_per100']['ci95']}" for p in ("P2", "RC1", "RC1_D2")), ""]
        pt = out["conditions"][c]["rc1_paths"]
        L += [f"Shown picture: {pt['shown_right_if_always_answered']} of {n} right if always answered; retake: {pt['retake_right_if_always_answered']} of {n}. "
              f"Confident but wrong on the shown picture: {pt['shown_confident_but_wrong']}; under the D1 rule these end "
              f"{pt['of_those_after_retake']['right']} right, {pt['of_those_after_retake']['wrong']} wrong, {pt['of_those_after_retake']['held_back']} held back.", ""]
    (od / "K14_breakdown.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); print("K14_BREAKDOWN_OK")


if __name__ == "__main__":
    main(sys.argv)
