"""Bonus: streaming demo over the full dataset.

Loads omi-health/medical-dialogue-to-soap-summary with streaming=True,
takes N records, runs them through llama-server, measures sustained throughput
without ever materializing the full dataset in memory.

Run while a llama-server is up (docker compose up). Defaults to 1000 records.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx
from datasets import load_dataset
from tqdm import tqdm

from ner.llama_client import DEFAULT_BASE, extract, wait_until_healthy
from ner.monitor import ResourceMonitor


async def _worker(sem, client, idx, dialogue, results, pbar):
    async with sem:
        r = await extract(client, idx, dialogue, base_url=DEFAULT_BASE)
    results.append(r)
    pbar.update(1)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="records to stream")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    print(f"Waiting for llama-server at {DEFAULT_BASE} ...")
    await wait_until_healthy(DEFAULT_BASE, timeout_s=120.0)

    print(f"Opening dataset stream ...")
    ds = load_dataset(
        "omi-health/medical-dialogue-to-soap-summary",
        split="train", streaming=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    pbar = tqdm(total=args.n, desc="streaming")
    results: list = []
    t0 = time.perf_counter()
    with ResourceMonitor() as mon:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
            tasks: list = []
            for i, row in enumerate(ds):
                if i >= args.n:
                    break
                t = asyncio.create_task(
                    _worker(sem, client, i, row["dialogue"], results, pbar)
                )
                tasks.append(t)
                # Cap pending tasks so we don't queue all N at once
                if len(tasks) >= args.concurrency * 4:
                    done, pending = await asyncio.wait(
                        tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    tasks = list(pending)
            if tasks:
                await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t0
    pbar.close()

    n_ok = sum(1 for r in results if not r.error)
    completion = sum(r.completion_tokens for r in results)
    summary = {
        "n_requested": args.n,
        "n_ok": n_ok,
        "n_total": len(results),
        "wall_seconds": round(wall_s, 2),
        "records_per_s": round(len(results) / wall_s, 3),
        "tokens_per_s": round(completion / wall_s, 2),
        "concurrency": args.concurrency,
        "monitor": mon.summary(),
    }
    out = ROOT / "results" / "streaming_demo.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
