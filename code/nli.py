"""Model-agnostic NLI scorer for the signals layer (imports torch/transformers only inside functions)."""
from __future__ import annotations

import json

import numpy as np

from signals import (NLI_TEMPLATES, NORMALIZER_VERSION, NLIConfig, canonical_hash, normalize_answer,
                     py_scalar)


_SUPPORTED_DTYPES = ("float16", "bfloat16", "float32")


def load_nli_model(cfg: NLIConfig, device: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if cfg.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"unsupported cfg.dtype {cfg.dtype!r}; expected one of {_SUPPORTED_DTYPES}")
    torch_dtype = getattr(torch, cfg.dtype)
    tok = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_id, revision=cfg.revision)
    # Cast after load: version-agnostic across transformers (`dtype=` vs `torch_dtype=` naming).
    model.eval().to(device=device, dtype=torch_dtype)
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    class_index = {}
    for i, name in id2label.items():
        for key in ("contradiction", "neutral", "entailment"):
            if key in name:
                class_index[key] = i
    missing = {"contradiction", "neutral", "entailment"} - set(class_index)
    if missing:
        raise ValueError(f"model labels missing {missing}; got {id2label}")
    return model, tok, class_index


def _resolved_revision(model, cfg) -> str:
    """Prefer the commit hash the hub resolved at load; fall back to the configured revision."""
    return getattr(getattr(model, "config", None), "_commit_hash", None) or cfg.revision


def _format(question, answer, variant):
    return NLI_TEMPLATES[variant].format(question=question, answer=answer)


def build_pair_inputs(answers, question, variant):
    """Return (uniq_sorted, pairs) where pairs is the full UxU row-major grid (diagonal included).

    Row-major order means the flat index k = i*U + j matches logits.reshape(-1, 3) exactly.
    """
    uniq = []
    for a in answers:
        n = normalize_answer(a)
        if n and n not in uniq:
            uniq.append(n)
    uniq.sort()
    pairs = [(_format(question, p, variant), _format(question, h, variant)) for p in uniq for h in uniq]
    return uniq, pairs


def score_pairs(pairs, U, model, tokenizer, cfg: NLIConfig, device):
    import torch
    if len(pairs) != U * U:
        raise ValueError(f"expected {U * U} pairs for U={U}, got {len(pairs)}")
    logits = np.zeros((U, U, 3), dtype=np.float32)
    if pairs:
        with torch.no_grad():
            for s in range(0, len(pairs), cfg.batch_size):
                batch = pairs[s:s + cfg.batch_size]
                enc = tokenizer([p for p, _ in batch], [h for _, h in batch], return_tensors="pt",
                                truncation=True, padding=True, max_length=cfg.max_length).to(device)
                out = model(**enc).logits.float().cpu().numpy()
                if not np.isfinite(out).all():
                    raise ValueError(f"non-finite logits from the NLI model in score_pairs "
                                     f"(pairs {s}..{s + len(batch)} of {len(pairs)}); "
                                     f"refusing to write a corrupt cache")
                logits.reshape(-1, 3)[s:s + len(batch)] = out
    return logits


def score_entailment_pairs(premises, hypotheses, model, tokenizer, cfg, device, class_index):
    import torch
    import torch.nn.functional as F
    out = []
    pairs = list(zip(premises, hypotheses))
    with torch.no_grad():
        for s in range(0, len(pairs), cfg.batch_size):
            batch = pairs[s:s + cfg.batch_size]
            enc = tokenizer([p for p, _ in batch], [h for _, h in batch], return_tensors="pt",
                            truncation=True, padding=True, max_length=cfg.max_length).to(device)
            logits = model(**enc).logits.float()
            if not np.isfinite(logits.cpu().numpy()).all():
                raise ValueError(f"non-finite logits from the NLI model in score_entailment_pairs "
                                 f"(pairs {s}..{s + len(batch)} of {len(pairs)})")
            out.append(F.softmax(logits, dim=-1)[:, class_index["entailment"]].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def score_item(item, model, tokenizer, cfg: NLIConfig, device, class_index) -> dict:
    row = {"item_id": py_scalar(item["item_id"]), "question": item["question"],
           "model_revision": _resolved_revision(model, cfg), "template_id": cfg.template_id, "dtype": cfg.dtype,
           "max_length": cfg.max_length, "batch_size": cfg.batch_size,
           "normalizer_version": NORMALIZER_VERSION, "nli_hash": cfg.nli_hash(),
           "entail_idx": class_index["entailment"], "neutral_idx": class_index["neutral"],
           "contra_idx": class_index["contradiction"],
           "id2label_json": json.dumps({str(v): k for k, v in class_index.items()}, sort_keys=True),
           "input_sha256": canonical_hash({"item_id": item["item_id"], "question": item["question"],
                                           "answers_txt": list(item["answers_txt"]),
                                           "answers_vis": list(item["answers_vis"])})}
    for set_name in ("txt", "vis"):
        answers = list(item[f"answers_{set_name}"])
        for variant in ("with_q", "no_q"):
            uniq, pairs = build_pair_inputs(answers, item["question"], variant)
            logits = score_pairs(pairs, len(uniq), model, tokenizer, cfg, device)
            index = {u: i for i, u in enumerate(uniq)}
            idxmap = [index.get(normalize_answer(a), -1) for a in answers]
            c = f"{set_name}_{variant}"
            row[f"uniq_{c}"] = uniq
            row[f"idxmap_{c}"] = idxmap
            row[f"logits_{c}"] = logits.reshape(-1)
            row[f"n_uniq_{c}"] = len(uniq)
            row[f"m_{c}"] = len(answers)
    return row


def checkpoint_mismatches(rows, items, cfg: NLIConfig) -> list:
    """Return checkpoint item_ids that don't match this run's items or NLI config (stale-resume guard)."""
    by_id = {it["item_id"]: it for it in items}
    expected_nli = cfg.nli_hash()
    bad = []
    for r in rows:
        it = by_id.get(r.get("item_id"))
        expected_input = None
        if it is not None:
            expected_input = canonical_hash({"item_id": it["item_id"], "question": it["question"],
                                             "answers_txt": list(it["answers_txt"]),
                                             "answers_vis": list(it["answers_vis"])})
        if (r.get("nli_hash") != expected_nli or expected_input is None
                or r.get("input_sha256") != expected_input):
            bad.append(r.get("item_id"))
    return bad


# ---------------------------- pre-cache checks (anchors / probe / fp16-fp32) ----------------------------

from scipy.stats import spearmanr

from signals import (ANCHORS_TRANSCRIBED, ELEPHANTS_ANCHOR_ANSWERS, ELEPHANTS_ANCHOR_QUESTION,
                     PROBE_TRIPLES, WII_ANCHOR_ANSWERS, WII_ANCHOR_QUESTION)
from signals import PRIMARY_CLUSTER_CONFIG, realize_signal


def _signal_with_logits(answers, question, model, tokenizer, cfg, device, class_index):
    uniq, pairs = build_pair_inputs(answers, question, PRIMARY_CLUSTER_CONFIG.question_variant)
    logits = score_pairs(pairs, len(uniq), model, tokenizer, cfg, device)
    index = {u: i for i, u in enumerate(uniq)}
    idxmap = [index.get(normalize_answer(a), -1) for a in answers]
    sig = realize_signal(answers, idxmap, logits, PRIMARY_CLUSTER_CONFIG.question_variant,
                         PRIMARY_CLUSTER_CONFIG, class_index["entailment"])
    sizes = sorted(np.bincount(sig["labels"]).tolist(), reverse=True) if sig["labels"].size else []
    return sig, sizes, uniq, logits


def signal_from_answers(answers, question, model, tokenizer, cfg, device, class_index):
    """Single signal path: answers -> (signal dict, sorted cluster sizes). Same code the gate uses."""
    sig, sizes, _, _ = _signal_with_logits(answers, question, model, tokenizer, cfg, device, class_index)
    return sig, sizes


def _probe_pairs():
    premises, hypotheses, buckets = [], [], []
    for a, b, u, c in PROBE_TRIPLES:
        for h, bucket in ((b, "para"), (u, "unrel"), (c, "contra")):
            premises.append(a)
            hypotheses.append(h)
            buckets.append(bucket)
    return premises, hypotheses, buckets


def run_precache_checks(model, tokenizer, class_index, cfg, device) -> dict:
    """Spec §13 anchor + probe checks, plus the raw logits they read (§13/§15 audit artifact).

    `report["artifacts"]` holds ndarray/str arrays: K04 saves it with `np.savez` and removes the
    key before JSON-serializing the report.
    """
    if not ANCHORS_TRANSCRIBED:
        raise RuntimeError("anchors not transcribed from the PDF (ANCHORS_TRANSCRIBED is False)")

    wii_u, wii_sizes, wii_uniq, wii_logits = _signal_with_logits(
        WII_ANCHOR_ANSWERS, WII_ANCHOR_QUESTION, model, tokenizer, cfg, device, class_index)
    wii_ok = (wii_sizes == [4, 4, 2]) and (0.55 <= wii_u["u"] <= 0.64)

    el_u, el_sizes, el_uniq, el_logits = _signal_with_logits(
        ELEPHANTS_ANCHOR_ANSWERS, ELEPHANTS_ANCHOR_QUESTION, model, tokenizer, cfg, device, class_index)
    el_ok = (el_sizes == [9, 1]) and (abs(el_u["u"] - 0.069) <= 0.05)

    premises, hypotheses, buckets = _probe_pairs()
    probe_p_ent = score_entailment_pairs(premises, hypotheses, model, tokenizer, cfg, device, class_index)
    para = [float(v) for v, b in zip(probe_p_ent, buckets) if b == "para"]
    unrel = [float(v) for v, b in zip(probe_p_ent, buckets) if b == "unrel"]
    contra = [float(v) for v, b in zip(probe_p_ent, buckets) if b == "contra"]
    probe_ok = (float(np.mean(para)) >= 0.80) and (float(np.mean(unrel)) <= 0.20) and (float(np.mean(contra)) <= 0.20)

    checks = {
        "wii": {"sizes": wii_sizes, "vse": wii_u["u"], "ok": bool(wii_ok)},
        "elephants": {"sizes": el_sizes, "vse": el_u["u"], "ok": bool(el_ok)},
        "probe": {"para": float(np.mean(para)), "unrel": float(np.mean(unrel)),
                  "contra": float(np.mean(contra)), "ok": bool(probe_ok)},
    }
    # Unicode (not object) string arrays: np.savez must not pickle the audit artifact, and the
    # audit load must work with np.load(..., allow_pickle=False) (review round 4).
    artifacts = {"wii_uniq": np.array(wii_uniq), "wii_logits": wii_logits,
                 "elephants_uniq": np.array(el_uniq), "elephants_logits": el_logits,
                 "probe_premises": np.array(premises),
                 "probe_hypotheses": np.array(hypotheses),
                 "probe_buckets": np.array(buckets), "probe_p_ent": probe_p_ent}
    return {"wii_ok": bool(wii_ok), "elephants_ok": bool(el_ok), "probe_ok": bool(probe_ok),
            "fp16_ok": None, "checks": checks, "artifacts": artifacts}


def fp16_vs_fp32_check(items, cfg, device, n_pairs=300) -> dict:
    """First n_pairs distinct normalized pairs from `items`; mean |dP_ent| <= 5e-3, Spearman >= 0.99."""
    pairs, seen = [], set()
    for it in items:
        for set_name in ("txt", "vis"):
            uniq, grid = build_pair_inputs(list(it[f"answers_{set_name}"]), it["question"],
                                           PRIMARY_CLUSTER_CONFIG.question_variant)
            for p, h in grid:
                if p != h and (p, h) not in seen:
                    seen.add((p, h)); pairs.append((p, h))
                if len(pairs) >= n_pairs:
                    break
            if len(pairs) >= n_pairs:
                break
        if len(pairs) >= n_pairs:
            break
    model16, tok, cidx = load_nli_model(cfg, device)
    p16 = score_entailment_pairs([p for p, _ in pairs], [h for _, h in pairs], model16, tok, cfg, device, cidx)
    del model16
    if device.startswith("cuda"):
        import torch
        torch.cuda.empty_cache()
    cfg32 = NLIConfig(**{**cfg.__dict__, "dtype": "float32"})
    model32, _, cidx32 = load_nli_model(cfg32, device)
    p32 = score_entailment_pairs([p for p, _ in pairs], [h for _, h in pairs], model32, tok, cfg32, device, cidx32)
    del model32
    if device.startswith("cuda"):
        import torch
        torch.cuda.empty_cache()
    mean_abs = float(np.mean(np.abs(p16 - p32)))
    rho = float(spearmanr(p16, p32).statistic)
    return {"n_pairs": len(pairs), "mean_abs_dP": mean_abs, "spearman": rho,
            "ok": bool(mean_abs <= 5e-3 and rho >= 0.99)}
