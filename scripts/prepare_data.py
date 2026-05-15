"""One-shot: pin 100 records and derive silver entities from SOAP."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ner.data import EVAL_PATH, build_eval_slice, load_eval  # noqa: E402
from ner.soap_silver import silver_from_record  # noqa: E402

SILVER_PATH = ROOT / "data" / "silver_entities.jsonl"


def main() -> int:
    print(f"Building {EVAL_PATH} ...")
    build_eval_slice()
    records = load_eval()
    print(f"  {len(records)} records")

    print(f"Deriving silver entities -> {SILVER_PATH} ...")
    with SILVER_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            silver = silver_from_record(rec)
            f.write(json.dumps(silver, ensure_ascii=False) + "\n")
    print(f"  done ({SILVER_PATH.stat().st_size:,} bytes)")

    print("\nFirst record sample:")
    print(json.dumps(records[0], ensure_ascii=False, indent=2)[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
