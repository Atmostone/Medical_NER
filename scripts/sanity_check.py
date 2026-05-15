"""Quick smoke test: feed 3 dialogues through a running llama-server.

Prerequisite: docker compose up with a model loaded.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx
from ner.data import load_eval
from ner.llama_client import DEFAULT_BASE, extract, wait_until_healthy


async def main() -> int:
    print(f"Waiting for llama-server at {DEFAULT_BASE} ...")
    await wait_until_healthy(DEFAULT_BASE, timeout_s=120.0)
    print("Server healthy.")

    records = load_eval()[:3]
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        for use_grammar in (False, True):
            print(f"\n{'='*60}\nuse_grammar={use_grammar}\n{'='*60}")
            for rec in records:
                r = await extract(
                    client, rec["id"], rec["dialogue"],
                    base_url=DEFAULT_BASE, use_grammar=use_grammar,
                )
                print(f"\n--- id={rec['id']} ---")
                print(f"prompt_toks={r.prompt_tokens}  comp_toks={r.completion_tokens}  "
                      f"ttft={r.ttft_ms:.0f}ms  gen={r.generation_ms:.0f}ms  "
                      f"tps={r.tokens_per_sec:.1f}")
                if r.error:
                    print(f"ERROR: {r.error}")
                else:
                    snippet = r.raw_response[:400].replace("\n", " ")
                    print(f"RESP: {snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
