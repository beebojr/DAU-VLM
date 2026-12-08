"""Thesis figure: risk vs coverage on Part B for one decision experiment.

Two curves answer a0 on the k most certain questions (k = 1..N), ranked by U (combined score) and by the best single
signal; the three-way policy P3 and its same-coverage comparison P2m are marked as points. Lower is better at every
coverage. Palette: reference categorical slots 1-2 (validated: CVD dE 24.7, normal dE 33.6, contrast >= 3:1).
"""
from __future__ import annotations

import numpy as np

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e6e5e0"


def risk_curve(scores, wrong):
    order = np.argsort(np.asarray(scores, float), kind="mergesort")
    w = np.asarray(wrong, bool)[order]
    k = np.arange(1, len(w) + 1)
    return k / len(w), np.cumsum(w) / k


def plot(r, d, ev, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    B = r["B"]; wB = d.wrong[B]
    cU, rU = risk_curve(r["U_B"], wB)
    cS, rS = risk_curve(d.signals[r["best_single"]][B], wB)
    p3, pm = ev["policies"]["P3_three_way"], ev["policies"]["P2m_U_matched_coverage"]
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=200)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.plot(cU, rU, color=BLUE, lw=2, label="answer the most certain (combined score U)")
    ax.plot(cS, rS, color=ORANGE, lw=2, ls=(0, (4, 2)), label=f"answer the most certain ({r['best_single']})")
    ax.axhline(ev["error_rate"], color=MUTED, lw=1, ls=":")
    ax.text(0.01, ev["error_rate"] + 0.012, f"always answer: risk {ev['error_rate']:.2f}", color=MUTED, fontsize=7.5)
    if p3["answered"]:
        ax.scatter([pm["coverage"]], [pm["risk"]], s=46, facecolor="white", edgecolor=BLUE, lw=1.8, zorder=3)
        ax.scatter([p3["coverage"]], [p3["risk"]], s=50, color=INK, edgecolor="white", lw=1.5, zorder=4)
        same = abs(p3["risk"] - pm["risk"]) < 0.01 and abs(p3["coverage"] - pm["coverage"]) < 0.01
        if same:                                       # the two policies coincide: one label, no clutter
            ax.annotate(f"answer / try again / abstain: risk {p3['risk']:.2f} at coverage {p3['coverage']:.2f}\n"
                        f"(same as answering the same number with a0 only)", (p3["coverage"], p3["risk"]),
                        xytext=(-250, 46), textcoords="offset points", fontsize=7.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        else:
            ax.annotate(f"answer / try again / abstain\nrisk {p3['risk']:.2f} at coverage {p3['coverage']:.2f}",
                        (p3["coverage"], p3["risk"]), xytext=(12, -26), textcoords="offset points", fontsize=7.5,
                        color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
            ax.annotate(f"same coverage, a0 only: risk {pm['risk']:.2f}", (pm["coverage"], pm["risk"]),
                        xytext=(-175, 34), textcoords="offset points", fontsize=7.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlim(0, 1.0); ax.set_ylim(0, ev["error_rate"] + 0.25)
    ax.set_xlabel("coverage (share of test questions answered)", color=INK, fontsize=8.5)
    ax.set_ylabel("risk (share of given answers that are wrong)", color=INK, fontsize=8.5)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    ax.set_title(title, color=INK, fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf")
    plt.close(fig)
