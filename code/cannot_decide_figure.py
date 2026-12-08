"""Figure for the 'what uncertainty can and cannot decide' study (reads CD_report.json)."""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
d = json.load(open(sys.argv[1])); out = sys.argv[2]
S = ("CONFIRM", "CONFIRM-4"); INK = "#0b0b0b"; C1, C2, C3 = "#9aa3ad", "#2a78d6", "#1baf7a"
fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.9), dpi=200)
w = 0.26; x = np.arange(2)
# panel 1: H1
v = [[d[s]["H1"]["auroc_photo_check"] for s in S], [d[s]["H1"]["auroc_a_img"] for s in S], [d[s]["H1"]["auroc_d_S3"] for s in S]]
for k, (vals, col, lab) in enumerate(zip(v, (C1, "#c9cdd2", C2), ("photo check score", "image-only probe", "self-check (sees question)"))):
    b = ax[0].bar(x + (k - 1) * w, vals, w * 0.92, color=col, label=lab)
    for xx, vv in zip(x + (k - 1) * w, vals): ax[0].text(xx, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=8.5)
ax[0].set_title("1  Does the damaged photo still\ngive a right answer?", fontsize=11, loc="left")
# panel 2: H2
names = [("ii_neg_S3", "self-check"), ("iii_vshare", "agreement"), ("i_img", "image probe"), ("iv_combined", "all combined")]
cols = ("#7d8792", "#b3bac2", "#dde1e5", C3)
for k, ((kk, lab), col) in enumerate(zip(names, cols)):
    vals = [d[s]["H2"]["auroc"][kk] for s in S]
    ax[1].bar(x + (k - 1.5) * 0.2, vals, 0.18, color=col, label=lab)
    for xx, vv in zip(x + (k - 1.5) * 0.2, vals): ax[1].text(xx, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=7.5)
ax[1].set_title("2  Will a new photo fix\na wrong answer?", fontsize=11, loc="left")
for a in ax[:2]:
    a.axhline(0.5, color=INK, lw=0.8, ls="--"); a.text(1.92, 0.508, "coin\nflip", fontsize=8, ha="right", va="bottom"); a.set_xlim(-0.55, 1.95)
    a.set_ylim(0.4, 0.98); a.set_xticks(x); a.set_xticklabels(S); a.set_ylabel("AUROC", fontsize=9)
    a.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
# panel 3: H3
amb = [d[s]["H3"]["gain_ambiguous"] for s in S]; clr = [d[s]["H3"]["gain_clearcut"] for s in S]
ax[2].bar(x - 0.15, clr, 0.28, color="#c9cdd2", label="people agree (≥ 8 of 10)")
ax[2].bar(x + 0.15, amb, 0.28, color=C2, label="people disagree (≤ 5 of 10)")
for xx, vv in list(zip(x - 0.15, clr)) + list(zip(x + 0.15, amb)): ax[2].text(xx, vv + 0.2, f"+{vv:.1f}", ha="center", fontsize=8.5)
ax[2].set_ylim(0, 14); ax[2].set_xticks(x); ax[2].set_xticklabels(S); ax[2].set_ylabel("extra right per 100 from a 2nd answer", fontsize=9)
ax[2].set_title("3  Does Qwen's own disagreement\nmark the questions people disagree on?", fontsize=11, loc="left")
ax[2].legend(fontsize=7.5, frameon=False, loc="upper left")
for a in ax:
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(out, facecolor="white"); print("ok")
