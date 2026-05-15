"""Async runner: feeds eval_100 through llama-server, writes per-record CSV."""
from __future__ import annotations

import asyncio
import csv
import json
import time
from pathlib import Path
from typing import Iterable

import httpx
from tqdm import tqdm

from .llama_client import DEFAULT_BASE, ExtractionResult, extract
from .monitor import ResourceMonitor


CSV_FIELDS = [
    "id", "model", "quant", "parallel", "use_grammar",
    "prompt_tokens", "completion_tokens", "total_tokens",
    "ttft_ms", "generation_ms", "total_ms", "tokens_per_sec",
    "error", "raw_response", "parsed_entities",
]


def _try_parse_json(s: str) -> list | None:
    """Best-effort JSON parse; returns None on failure."""
    s = s.strip()
    # Some models still wrap with code fences despite the prompt
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
    s = s.strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, list) else None
    except json.JSONDecodeError:
        return None


async def _worker(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    rec: dict,
    base_url: str,
    use_grammar: bool,
    pbar: tqdm | None,
) -> ExtractionResult:
    async with sem:
        result = await extract(
            client, rec["id"], rec["dialogue"],
            base_url=base_url, use_grammar=use_grammar,
        )
    if pbar is not None:
        pbar.update(1)
    return result


async def run_extraction(
    records: Iterable[dict],
    *,
    model: str,
    quant: str,
    parallel: int,
    out_csv: Path,
    base_url: str = DEFAULT_BASE,
    use_grammar: bool = True,
    show_progress: bool = True,
) -> dict:
    """Run NER extraction over records with `parallel` concurrent requests.

    Writes per-record CSV and returns aggregate stats (incl. monitor summary).
    """
    records = list(records)
    sem = asyncio.Semaphore(parallel)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(total=len(records), desc=f"{model}/{quant} p={parallel}") if show_progress else None

    t0 = time.perf_counter()
    with ResourceMonitor() as mon:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
            tasks = [_worker(sem, client, r, base_url, use_grammar, pbar) for r in records]
            results: list[ExtractionResult] = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t0
    if pbar is not None:
        pbar.close()

    # Sort by id for stable output
    results.sort(key=lambda r: r.id)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in results:
            parsed = _try_parse_json(r.raw_response) if not r.error else None
            writer.writerow({
                "id": r.id,
                "model": model,
                "quant": quant,
                "parallel": parallel,
                "use_grammar": use_grammar,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "total_tokens": r.total_tokens,
                "ttft_ms": f"{r.ttft_ms:.1f}",
                "generation_ms": f"{r.generation_ms:.1f}",
                "total_ms": f"{r.total_ms:.1f}",
                "tokens_per_sec": f"{r.tokens_per_sec:.2f}",
                "error": r.error,
                "raw_response": r.raw_response,
                "parsed_entities": json.dumps(parsed, ensure_ascii=False) if parsed is not None else "",
            })

    n = len(results)
    n_ok = sum(1 for r in results if not r.error)
    completion_total = sum(r.completion_tokens for r in results)
    prompt_total = sum(r.prompt_tokens for r in results)
    return {
        "model": model,
        "quant": quant,
        "parallel": parallel,
        "n_records": n,
        "n_ok": n_ok,
        "wall_seconds": round(wall_s, 2),
        "throughput_records_per_s": round(n / wall_s, 3) if wall_s > 0 else 0.0,
        "throughput_tokens_per_s": round(completion_total / wall_s, 2) if wall_s > 0 else 0.0,
        "prompt_tokens_total": prompt_total,
        "completion_tokens_total": completion_total,
        "monitor": mon.summary(),
        "csv_path": str(out_csv),
    }
