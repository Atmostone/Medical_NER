"""Load and pin a deterministic 100-record evaluation slice."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

from datasets import load_dataset

DATASET_ID = "omi-health/medical-dialogue-to-soap-summary"
EVAL_PATH = Path(__file__).resolve().parents[2] / "data" / "eval_100.jsonl"
SAMPLE_SIZE = 100
SEED = 42


def build_eval_slice(force: bool = False) -> Path:
    """Sample 100 records (seed=42) and write to data/eval_100.jsonl.

    Idempotent: if the file exists, returns immediately unless force=True.
    """
    if EVAL_PATH.exists() and not force:
        return EVAL_PATH

    ds = load_dataset(DATASET_ID, split="train")
    rng = random.Random(SEED)
    indices = rng.sample(range(len(ds)), SAMPLE_SIZE)
    indices.sort()

    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_PATH.open("w", encoding="utf-8") as f:
        for i, idx in enumerate(indices):
            row = ds[idx]
            record = {
                "id": i,
                "source_index": idx,
                "dialogue": row["dialogue"],
                "soap": row["soap"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return EVAL_PATH


def iter_eval() -> Iterator[dict]:
    """Yield records from data/eval_100.jsonl."""
    if not EVAL_PATH.exists():
        raise FileNotFoundError(
            f"{EVAL_PATH} not found — run scripts/prepare_data.py first"
        )
    with EVAL_PATH.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def load_eval() -> list[dict]:
    return list(iter_eval())
