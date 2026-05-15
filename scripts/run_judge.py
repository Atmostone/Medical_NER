"""Run GLM-5.1 judge over extraction CSVs.

For each (model, quant) we judge the p=1 CSV (output is identical across
concurrency levels with temperature=0, so judging the others is redundant).
Output: results/judge/<model>__<quant>.jsonl + judge stats merged into the
benchmark summary in results/judge_summary.json.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

load_dotenv(ROOT / ".env")

from ner.data import load_eval
from ner.judge import judge_one, make_client

EXTRACTIONS_DIR = ROOT / "results" / "extractions"
JUDGE_DIR = ROOT / "results" / "judge"


async def _judge_csv(csv_path: Path, dialogues_by_id: dict[int, str],
                     concurrency: int) -> dict:
    """Resumable judge: load existing successful judgments, only redo failed/missing."""
    client = make_client()
    sem = asyncio.Semaphore(concurrency)
    out_jsonl = JUDGE_DIR / (csv_path.stem.rsplit("__", 1)[0] + ".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Load any previous successful judgments so we can resume.
    prior: dict[int, dict] = {}
    if out_jsonl.exists():
        with out_jsonl.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if not rec.get("error"):  # success → keep
                        prior[int(rec["id"])] = rec
                except json.JSONDecodeError:
                    continue
    print(f"  resume: keeping {len(prior)} prior successful records")

    async def one(row):
        rec_id = int(row["id"])
        if rec_id in prior:
            return None, None  # already done
        dialogue = dialogues_by_id[rec_id]
        try:
            entities = json.loads(row.get("parsed_entities", "") or "[]")
        except json.JSONDecodeError:
            entities = []
        async with sem:
            result = await judge_one(client, rec_id, dialogue, entities)
        return result, entities

    results = []
    pbar = tqdm(total=len(rows) - len(prior), desc=csv_path.stem)
    for coro in asyncio.as_completed([one(r) for r in rows]):
        r, ents = await coro
        if r is None:
            continue
        results.append((r, ents))
        pbar.update(1)
    pbar.close()

    # Merge with priors: priors keep their original entity counts, new ones from results
    merged_by_id: dict[int, dict] = dict(prior)
    for r, ents in results:
        merged_by_id[r.record_id] = {
            "id": r.record_id,
            "n_extracted": len(ents),
            "verdicts": r.verdicts,
            "missed": r.missed,
            "error": r.error,
        }
    # Get all expected IDs and merge in row order
    ids_in_csv = [int(row["id"]) for row in rows]
    final_records = [merged_by_id.get(rid, {
        "id": rid, "n_extracted": 0, "verdicts": [], "missed": [], "error": "missing"
    }) for rid in ids_in_csv]

    # Save per-record judgments (overwrite — includes priors + new)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in final_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Aggregate over final_records
    n_judged = n_correct = n_partial = n_wrong_type = n_spurious = n_missed = 0
    n_extracted = n_errors = 0
    for rec in final_records:
        n_extracted += rec.get("n_extracted", 0)
        if rec.get("error"):
            n_errors += 1
            continue
        verdicts = rec.get("verdicts", []) or []
        # Some GLM responses occasionally emit nested arrays; flatten defensively.
        flat: list[dict] = []
        for v in verdicts:
            if isinstance(v, dict):
                flat.append(v)
            elif isinstance(v, list):
                flat.extend(x for x in v if isinstance(x, dict))
        n_judged += len(flat)
        for v in flat:
            verd = v.get("verdict", "")
            if verd == "correct": n_correct += 1
            elif verd == "partial": n_partial += 1
            elif verd == "wrong_type": n_wrong_type += 1
            elif verd == "spurious": n_spurious += 1
        n_missed += len(rec.get("missed", []) or [])

    accuracy = n_correct / n_judged if n_judged > 0 else 0.0
    soft_accuracy = (n_correct + 0.5 * n_partial) / n_judged if n_judged > 0 else 0.0
    return {
        "csv": csv_path.name,
        "n_records": len(rows),
        "n_extracted": n_extracted,
        "n_judged": n_judged,
        "n_correct": n_correct,
        "n_partial": n_partial,
        "n_wrong_type": n_wrong_type,
        "n_spurious": n_spurious,
        "n_missed_by_judge": n_missed,
        "n_errors": n_errors,
        "judge_accuracy": round(accuracy, 4),
        "judge_soft_accuracy": round(soft_accuracy, 4),
        "out": str(out_jsonl),
    }


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=4,
                    help="parallel GLM requests")
    ap.add_argument("--parallel-level", type=int, default=1,
                    help="which extraction CSV variant to judge (by client parallel)")
    ap.add_argument("--csvs", nargs="*", default=None,
                    help="explicit CSV filenames to judge (overrides parallel-level)")
    args = ap.parse_args()

    if not os.environ.get("ZAI_API_KEY"):
        print("ERROR: ZAI_API_KEY not set", file=sys.stderr)
        return 1

    if args.csvs:
        csv_paths = [EXTRACTIONS_DIR / c for c in args.csvs]
    else:
        csv_paths = sorted(EXTRACTIONS_DIR.glob(f"*__p{args.parallel_level}.csv"))
    csv_paths = [p for p in csv_paths if p.exists()]
    if not csv_paths:
        print(f"No extraction CSVs found in {EXTRACTIONS_DIR}", file=sys.stderr)
        return 1
    print(f"Judging: {[p.name for p in csv_paths]}")

    records = load_eval()
    dialogues_by_id = {r["id"]: r["dialogue"] for r in records}

    summaries = []
    for csv_path in csv_paths:
        summary = await _judge_csv(csv_path, dialogues_by_id, args.concurrency)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        summaries.append(summary)

    out = ROOT / "results" / "judge_summary.json"
    out.write_text(json.dumps(summaries, ensure_ascii=False, indent=2))
    print(f"\nSummary: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
