"""K04 anchor diagnostic: is a failed anchor check an implementation defect? (spec §13 "permitted response")

Context (2026-10-25, first real DeBERTa run): Wii clustered [4, 3, 2, 1] (paper [4, 4, 2]) and elephants
[8, 1, 1] (paper [9, 1]) while the probe and fp16 checks passed. Spec §13 allows fixing implementation
defects (label index, dtype, normalizer, template as written) and forbids changing the model, templates
or the primary config to pass. If a defect-free implementation still fails, the deviation is recorded and
K04 continues with FORCE_CONTINUE = True, gate unchanged.

This module decides "defect-free" mechanically, with a rule fixed by the student BEFORE any gate result:
  1. the real checkpoint loads with no missing / unexpected / mismatched weights (benign buffers excepted);
  2. the label index is the same as in an independent reference environment (transformers 4.46.3);
  3. the tokens fed to the model equal the reference's canonical slow sentencepiece tokenization;
  4. entailment probabilities agree with the reference within MAX_DP on every anchor pair;
  5. the reference logits give the same cluster sizes as ours.
Probe and fp16 checks are never covered by this rule (K04 notebook guard after Cell 4).

Pure CPU / numpy here; the reference run is code/anchor_ref_tf4.py in a separate process.
"""
from __future__ import annotations

import numpy as np

from nli import build_pair_inputs, score_pairs
from signals import (ELEPHANTS_ANCHOR_ANSWERS, ELEPHANTS_ANCHOR_QUESTION, PRIMARY_CLUSTER_CONFIG,
                     WII_ANCHOR_ANSWERS, WII_ANCHOR_QUESTION, convert_logits_to_pent, normalize_answer,
                     realize_signal)
from vse import nli_to_distance

MAX_DP = 0.02                     # |P_ent(ours) - P_ent(reference)|; fp16 noise across versions is ~1e-3
BENIGN_KEY_SUFFIXES = ("position_ids",)   # non-persistent buffers that some versions list as missing/unexpected
PAPER = {"wii": [4, 4, 2], "elephants": [9, 1]}


def build_sets() -> dict:
    """The two anchors as unique strings + the full U x U with-question pair grid (same as the cache)."""
    out = {}
    for name, (q, ans) in {"wii": (WII_ANCHOR_QUESTION, WII_ANCHOR_ANSWERS),
                           "elephants": (ELEPHANTS_ANCHOR_QUESTION, ELEPHANTS_ANCHOR_ANSWERS)}.items():
        uniq, pairs = build_pair_inputs(ans, q, PRIMARY_CLUSTER_CONFIG.question_variant)
        out[name] = {"question": q, "answers": list(ans), "uniq": uniq, "pairs": [list(p) for p in pairs]}
    return out


def cluster_from_logits(answers, uniq, logits, entail_idx):
    """Same path as the cache/gate: realize_signal on the answer multiset. Returns sizes, u, label per unique string."""
    U = len(uniq)
    L = np.asarray(logits, dtype=np.float32).reshape(U, U, 3)
    index = {u: i for i, u in enumerate(uniq)}
    idxmap = [index.get(normalize_answer(a), -1) for a in answers]
    sig = realize_signal(answers, idxmap, L, PRIMARY_CLUSTER_CONFIG.question_variant, PRIMARY_CLUSTER_CONFIG, entail_idx)
    labels = np.asarray(sig["labels"])
    sizes = sorted(np.bincount(labels).tolist(), reverse=True) if labels.size else []
    # realize_signal orders the valid answers by their normalized string (stable); map back to unique strings
    norm_sorted = sorted(normalize_answer(a) for a in answers if normalize_answer(a))
    per_uniq = {}
    for s, lab in zip(norm_sorted, labels.tolist()):
        per_uniq.setdefault(s, lab)
    return sizes, float(sig["u"]), per_uniq


def run_current(sets, model, tokenizer, cfg, device, class_index) -> dict:
    """Score the anchor grids in THIS environment (the one K04 uses) and record the exact token ids."""
    res = {}
    for name, s in sets.items():
        pairs = [tuple(p) for p in s["pairs"]]
        logits = score_pairs(pairs, len(s["uniq"]), model, tokenizer, cfg, device)
        ids = [list(map(int, tokenizer(p, h)["input_ids"])) for p, h in pairs]
        res[name] = {"logits": logits.reshape(-1, 3).tolist(), "ids": ids}
    return res


def _entail_probs(flat_logits, U, entail_idx):
    return convert_logits_to_pent(np.asarray(flat_logits, dtype=np.float64).reshape(U, U, 3), entail_idx)


def _non_benign(keys):
    return [k for k in (keys or []) if not str(k).endswith(BENIGN_KEY_SUFFIXES)]


def library_check(sets, cur, ref, load_info_cur, class_index) -> dict:
    """Apply the 5-point rule (module docstring). Returns a JSON-able dict with `no_library_defect`."""
    entail_cur = int(class_index["entailment"])
    ref_id2label = {int(k): str(v).lower() for k, v in ref["id2label"].items()}
    ref_entail = [i for i, n in ref_id2label.items() if "entail" in n]
    issues, per_set = [], {}

    load_bad = {k: _non_benign(load_info_cur.get(k)) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    load_bad_ref = {k: _non_benign(ref.get(k.replace("_keys", ""))) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if any(load_bad.values()):
        issues.append(f"weights not loaded cleanly here: {load_bad}")
    if any(load_bad_ref.values()):
        issues.append(f"weights not loaded cleanly in the reference: {load_bad_ref}")
    if ref_entail != [entail_cur]:
        issues.append(f"entailment index differs: here {entail_cur}, reference {ref_entail}")

    for name, s in sets.items():
        U = len(s["uniq"])
        r = ref["sets"][name]
        ids_slow = cur[name]["ids"] == r["ids_slow"]
        ids_fast = cur[name]["ids"] == r["ids_fast"]
        p_cur = _entail_probs(cur[name]["logits"], U, entail_cur)
        p_ref = _entail_probs(r["logits"], U, ref_entail[0] if ref_entail else entail_cur)
        max_dp = float(np.abs(p_cur - p_ref).max())
        sz_cur, u_cur, _ = cluster_from_logits(s["answers"], s["uniq"], cur[name]["logits"], entail_cur)
        sz_ref, u_ref, _ = cluster_from_logits(s["answers"], s["uniq"], r["logits"], ref_entail[0] if ref_entail else entail_cur)
        per_set[name] = {"tokens_equal_ref_slow": ids_slow, "tokens_equal_ref_fast": ids_fast, "max_abs_dP": max_dp,
                         "sizes_here": sz_cur, "sizes_ref": sz_ref, "u_here": u_cur, "u_ref": u_ref, "sizes_paper": PAPER[name]}
        if not ids_slow:
            issues.append(f"{name}: tokens differ from the reference slow sentencepiece tokenizer")
        if max_dp > MAX_DP:
            issues.append(f"{name}: entailment probabilities differ from the reference by {max_dp:.4f} > {MAX_DP}")
        if sz_cur != sz_ref:
            issues.append(f"{name}: cluster sizes differ from the reference ({sz_cur} vs {sz_ref})")
    return {"no_library_defect": not issues, "issues": issues, "per_set": per_set,
            "reference": {"transformers": ref.get("transformers"), "torch": ref.get("torch"), "device": ref.get("device")},
            "load_info_here": {k: [str(x) for x in (load_info_cur.get(k) or [])] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")},
            "rule": "no_library_defect iff clean weight load (both), same entailment index, tokens == reference slow "
                    f"sentencepiece, max |dP_ent| <= {MAX_DP}, same cluster sizes from reference logits"}


def explain(name, s, flat_logits, entail_idx) -> str:
    """Readable account of WHY the anchor clusters the way it does: P(row entails column), the 'mean'
    distance the clusterer uses (cut 0.5, average linkage), and the cluster of each unique answer."""
    uniq = s["uniq"]
    U = len(uniq)
    P = _entail_probs(flat_logits, U, entail_idx)
    D = nli_to_distance(P, mode=PRIMARY_CLUSTER_CONFIG.nli_mode)
    sizes, u, per_uniq = cluster_from_logits(s["answers"], uniq, flat_logits, entail_idx)
    counts = {x: sum(normalize_answer(a) == x for a in s["answers"]) for x in uniq}
    w = max(len(x) for x in uniq)
    short = [f"[{i}]" for i in range(U)]
    lines = [f"{name}: sizes {sizes} (paper {PAPER[name]}), u = {u:.3f}   question: {s['question']!r}", "",
             "unique answers (count, cluster):"]
    lines += [f"  [{i}] {x:<{w}}  x{counts[x]}  cluster {per_uniq.get(x)}" for i, x in enumerate(uniq)]
    lines += ["", "P(row entails column):", "      " + "".join(f"{c:>7}" for c in short)]
    lines += [f"  {short[i]:<4}" + "".join(f"{P[i, j]:7.3f}" for j in range(U)) for i in range(U)]
    lines += ["", f"distance d = 1 - (P + P^T)/2 (merge needs average-linkage d <= {PRIMARY_CLUSTER_CONFIG.cut}):",
              "      " + "".join(f"{c:>7}" for c in short)]
    lines += [f"  {short[i]:<4}" + "".join(f"{D[i, j]:7.3f}" for j in range(U)) for i in range(U)]
    return "\n".join(lines)
