"""K01 cache + signals sanity metrics (torch-free)."""
from __future__ import annotations

import numpy as np

from signals import normalize_answer


def _uniq_count(answers) -> int:
    return len({normalize_answer(a) for a in answers if normalize_answer(a) != ""})


def k01_sanity(df) -> dict:
    """Cache sanity metrics. `frac_*_single_string` counts items whose non-empty samples collapse
    to one unique string — the T=0-like failure mode that would void the sampling-based signals."""
    uniq = []
    total_txt = empty_txt = total_vis = empty_vis = 0
    txt_single = vis_single = 0
    for _, row in df.iterrows():
        for col in ("answers_txt", "answers_vis"):
            ans = list(row[col])
            n_empty = sum(1 for a in ans if normalize_answer(a) == "")
            n_uniq = _uniq_count(ans)
            if col == "answers_txt":
                total_txt += len(ans)
                empty_txt += n_empty
                txt_single += int(n_uniq == 1)
            else:
                total_vis += len(ans)
                empty_vis += n_empty
                vis_single += int(n_uniq == 1)
            uniq.append(n_uniq)
    n_m = df["seed_model"].nunique() if "seed_model" in df else 0
    n_p = df["seed_perturb"].nunique() if "seed_perturb" in df else 0
    n_rows = max(len(df), 1)
    return {"unique_string_median": float(np.median(uniq)) if uniq else float("nan"),
            "empty_rate_txt": empty_txt / max(total_txt, 1),
            "empty_rate_vis": empty_vis / max(total_vis, 1),
            "frac_txt_single_string": txt_single / n_rows,
            "frac_vis_single_string": vis_single / n_rows,
            "n_unique_seed_model": int(n_m), "n_unique_seed_perturb": int(n_p),
            "seeds_ok": bool(n_m == 1 and n_p > 1)}


def signals_sanity(df) -> dict:
    tx = df["u_txt"].to_numpy(float)
    vi = df["u_vis"].to_numpy(float)
    both = np.isfinite(tx) & np.isfinite(vi)
    frac = float(np.mean(vi[both] > tx[both])) if both.any() else float("nan")
    return {"frac_uvis_gt_utxt_proxy": frac,
            "undefined_frac_txt": float(np.mean(~np.isfinite(tx))),
            "undefined_frac_vis": float(np.mean(~np.isfinite(vi)))}
