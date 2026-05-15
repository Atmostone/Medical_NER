"""Orchestrate the benchmark grid: 4 model×quant × {1,2,4,8} concurrency.

For each model file:
  1. docker compose down (if up), up with that MODEL_FILE and --parallel 8
  2. wait until healthy
  3. for client_concurrency in [1, 2, 4, 8]:
       run_extraction → results/extractions/<model>_<quant>_p<N>.csv
  4. docker compose down

The server is brought up once per model with --parallel 8 (max we care about),
then the client semaphore controls actual concurrency. This avoids restarting
docker between parallelism levels (saves ~15s × 12 = 3 min).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ner.data import load_eval
from ner.llama_client import DEFAULT_BASE, wait_until_healthy
from ner.pipeline import run_extraction


COMPOSE_FILE = ROOT / "docker" / "compose.yml"
DOCKER_ENV_FILE = ROOT / "docker" / ".env"
RESULTS_DIR = ROOT / "results" / "extractions"

# Model file → (display_name, quant_label)
MODELS = [
    ("Qwen3.5-9B-Q4_K_M.gguf", ("qwen3.5-9b", "Q4_K_M")),
    ("Qwen3.5-9B-UD-Q2_K_XL.gguf", ("qwen3.5-9b", "UD-Q2_K_XL")),
    ("gemma-4-E4B-it-Q4_K_M.gguf", ("gemma-4-e4b", "Q4_K_M")),
    ("gemma-4-E4B-it-UD-Q2_K_XL.gguf", ("gemma-4-e4b", "UD-Q2_K_XL")),
]

# NOTE: parallel=8 dropped — Qwen3.5-9B-Q4 + GDN recurrent state + KV cache OOMs on 8GB VRAM
CONCURRENCY_LEVELS = [1, 2, 4]


def _set_env_for_docker(model_file: str, parallel: int, ctx: int, ngl: int) -> None:
    """Write docker/.env so compose picks up the right model and params."""
    lines = [
        f"MODEL_FILE={model_file}",
        f"PARALLEL={parallel}",
        f"CTX={ctx}",
        f"NGL={ngl}",
        "THREADS=4",
        "BATCH_SIZE=2048",
        "UBATCH_SIZE=512",
    ]
    DOCKER_ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _docker_compose(*args: str) -> None:
    cmd = ["docker", "compose", "-f", str(COMPOSE_FILE), *args]
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


async def _bench_one_model(model_file: str, display_name: str, quant: str,
                           records: list, parallel_levels: list[int],
                           ctx: int, ngl: int) -> list[dict]:
    """Bring up server with one model, run all concurrency levels."""
    max_par = max(parallel_levels)
    print(f"\n{'#'*70}\n# {display_name} / {quant}  (server --parallel {max_par})\n{'#'*70}")
    _set_env_for_docker(model_file, parallel=max_par, ctx=ctx, ngl=ngl)
    _docker_compose("down", "--remove-orphans")
    _docker_compose("up", "-d")
    try:
        await wait_until_healthy(DEFAULT_BASE, timeout_s=300.0)
        print(f"Server up. Sleeping 3s for warm-up...")
        time.sleep(3)

        results = []
        for p in parallel_levels:
            out_csv = RESULTS_DIR / f"{display_name}__{quant}__p{p}.csv"
            stats = await run_extraction(
                records, model=display_name, quant=quant, parallel=p,
                out_csv=out_csv, use_grammar=True,
            )
            print(json.dumps(stats, ensure_ascii=False, indent=2))
            results.append(stats)
        return results
    finally:
        _docker_compose("down")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None,
                    help="restrict to a subset of model files (substring match)")
    ap.add_argument("--parallel", nargs="*", type=int, default=CONCURRENCY_LEVELS)
    ap.add_argument("--ctx", type=int, default=8192,
                    help="server total ctx; n_ctx_seq = ctx/parallel must fit "
                         "prompt (~1200 tok) + completion budget")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--limit", type=int, default=None, help="limit records (debug)")
    args = ap.parse_args()

    records = load_eval()
    if args.limit:
        records = records[: args.limit]
    print(f"Loaded {len(records)} records")

    selected = MODELS
    if args.models:
        selected = [(mf, meta) for (mf, meta) in MODELS
                    if any(s in mf for s in args.models)]
    print(f"Selected models: {[mf for mf, _ in selected]}")

    all_stats: list[dict] = []
    for model_file, (name, quant) in selected:
        gguf = ROOT / "docker" / "models" / model_file
        if not gguf.exists():
            print(f"!! {gguf} missing, skipping", file=sys.stderr)
            continue
        stats = await _bench_one_model(
            model_file, name, quant, records, args.parallel, args.ctx, args.ngl,
        )
        all_stats.extend(stats)

    summary_path = ROOT / "results" / "benchmark_summary.json"
    summary_path.write_text(json.dumps(all_stats, ensure_ascii=False, indent=2))
    print(f"\nSummary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
