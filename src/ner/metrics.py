"""Set-match P/R/F1 with substring tolerance against silver entities."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ENTITY_TYPES = ["SYMPTOM", "DIAGNOSIS", "MEDICATION", "DOSAGE", "DURATION", "SIDE_EFFECT"]

# Map between silver-key names and entity-type labels
TYPE_TO_SILVER = {
    "SYMPTOM": "symptoms",
    "DIAGNOSIS": "diagnoses",
    "MEDICATION": "medications",
    "DOSAGE": "dosages",
    "DURATION": "durations",
    "SIDE_EFFECT": "side_effects",
}


_PUNCT_RE = re.compile(r"[^\w\s\-/.]")
_WS_RE = re.compile(r"\s+")


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def is_match(predicted: str, gold: str) -> bool:
    """Substring tolerance: predicted matches gold if one contains the other.

    Handles cases like:
      - pred 'severe abdominal pain' vs gold 'abdominal pain' → match
      - pred 'meningitis' vs gold 'bacterial meningitis' → match
    """
    p, g = normalize(predicted), normalize(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    if len(p) >= 3 and p in g:
        return True
    if len(g) >= 3 and g in p:
        return True
    return False


def score_one(predicted: list[str], gold: list[str]) -> tuple[int, int, int]:
    """Return (tp, fp, fn) for a single record/type pair, with substring match."""
    if not predicted and not gold:
        return 0, 0, 0
    matched_gold = set()
    tp = 0
    for p in predicted:
        for i, g in enumerate(gold):
            if i in matched_gold:
                continue
            if is_match(p, g):
                tp += 1
                matched_gold.add(i)
                break
    fp = len(predicted) - tp
    fn = len(gold) - len(matched_gold)
    return tp, fp, fn


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def predicted_by_type(parsed: list[dict] | None) -> dict[str, list[str]]:
    """Group [{type, text}, ...] -> {type: [text, ...]}."""
    out = {t: [] for t in ENTITY_TYPES}
    if not parsed:
        return out
    for item in parsed:
        if not isinstance(item, dict):
            continue
        t = str(item.get("type", "")).upper()
        text = str(item.get("text", "")).strip()
        if t in out and text:
            out[t].append(text)
    return out


def evaluate_csv(csv_path: Path, silver_path: Path) -> list[dict]:
    """Score one extraction CSV against silver, return per-type rows.

    Output rows include: model, quant, parallel, type, tp, fp, fn, P, R, F1.
    """
    import pandas as pd

    df = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
    silver_by_id = {
        rec["id"]: rec
        for rec in (json.loads(l) for l in silver_path.open(encoding="utf-8"))
    }

    counters = {t: Counter() for t in ENTITY_TYPES}
    for _, row in df.iterrows():
        rec_id = int(row["id"])
        silver = silver_by_id.get(rec_id, {})
        parsed_str = str(row.get("parsed_entities", "") or "").strip()
        try:
            parsed = json.loads(parsed_str) if parsed_str else []
        except json.JSONDecodeError:
            parsed = []
        pred = predicted_by_type(parsed)
        for t in ENTITY_TYPES:
            silver_key = TYPE_TO_SILVER[t]
            gold = silver.get(silver_key, [])
            tp, fp, fn = score_one(pred[t], gold)
            counters[t]["tp"] += tp
            counters[t]["fp"] += fp
            counters[t]["fn"] += fn

    model = df["model"].iloc[0] if "model" in df.columns and len(df) else ""
    quant = df["quant"].iloc[0] if "quant" in df.columns and len(df) else ""
    parallel = int(df["parallel"].iloc[0]) if "parallel" in df.columns and len(df) else 0

    rows = []
    for t in ENTITY_TYPES:
        c = counters[t]
        p, r, f1 = precision_recall_f1(c["tp"], c["fp"], c["fn"])
        rows.append({
            "model": model, "quant": quant, "parallel": parallel,
            "type": t, "tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
            "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
        })

    # Micro-average across all types
    tp_sum = sum(counters[t]["tp"] for t in ENTITY_TYPES)
    fp_sum = sum(counters[t]["fp"] for t in ENTITY_TYPES)
    fn_sum = sum(counters[t]["fn"] for t in ENTITY_TYPES)
    p, r, f1 = precision_recall_f1(tp_sum, fp_sum, fn_sum)
    rows.append({
        "model": model, "quant": quant, "parallel": parallel,
        "type": "MICRO", "tp": tp_sum, "fp": fp_sum, "fn": fn_sum,
        "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
    })
    return rows
