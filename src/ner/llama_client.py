"""Async client for llama.cpp server's OpenAI-compatible endpoint.

We hit POST /v1/chat/completions with messages and an extra `grammar` field
(llama.cpp's GBNF extension). The response includes both `usage` (OpenAI-style
prompt/completion token counts) and `timings` (llama.cpp's prompt_ms,
predicted_ms, etc.) — we capture both.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


DEFAULT_BASE = "http://localhost:8080"


@dataclass
class ExtractionResult:
    id: int
    raw_response: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    ttft_ms: float
    generation_ms: float
    total_ms: float
    tokens_per_sec: float
    error: str = ""
    timings: dict[str, Any] = field(default_factory=dict)


def _load_prompt_template() -> tuple[str, str]:
    """Split prompts/ner_extraction.txt into (system, user_template) blocks."""
    path = Path(__file__).resolve().parents[2] / "prompts" / "ner_extraction.txt"
    text = path.read_text(encoding="utf-8")
    # Split on the SYSTEM:/USER: markers we put in the file
    sys_marker, usr_marker = "SYSTEM:\n", "\nUSER:\n"
    assert sys_marker in text and usr_marker in text, "prompt template malformed"
    after_sys = text.split(sys_marker, 1)[1]
    system_part, user_part = after_sys.split(usr_marker, 1)
    return system_part.strip(), user_part.strip()


def _load_grammar() -> str:
    path = Path(__file__).resolve().parents[2] / "grammars" / "ner.gbnf"
    return path.read_text(encoding="utf-8")


SYSTEM_PROMPT, USER_TEMPLATE = _load_prompt_template()
NER_GRAMMAR = _load_grammar()


async def extract(
    client: httpx.AsyncClient,
    dialogue_id: int,
    dialogue: str,
    *,
    base_url: str = DEFAULT_BASE,
    use_grammar: bool = True,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> ExtractionResult:
    """Single async extraction request."""
    user_msg = USER_TEMPLATE.replace("{dialogue}", dialogue)
    payload: dict[str, Any] = {
        "model": "local",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": True,
        # Disable Qwen3.5 thinking mode so the model emits answer directly,
        # not inside <think>...</think> (which lands in reasoning_content).
        # Gemma's template ignores this kwarg silently.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if use_grammar:
        payload["grammar"] = NER_GRAMMAR

    t0 = time.perf_counter()
    try:
        resp = await client.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            timeout=httpx.Timeout(300.0),
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:  # noqa: BLE001 - we want broad capture into CSV
        return ExtractionResult(
            id=dialogue_id, raw_response="",
            prompt_tokens=0, completion_tokens=0, total_tokens=0,
            ttft_ms=0.0, generation_ms=0.0,
            total_ms=(time.perf_counter() - t0) * 1000,
            tokens_per_sec=0.0,
            error=f"{type(e).__name__}: {e}",
        )

    t_total = (time.perf_counter() - t0) * 1000
    msg = data["choices"][0]["message"]
    # Some models (Qwen3.5 with thinking enabled) put output into reasoning_content;
    # we read content first, fall back to reasoning_content if empty.
    content = msg.get("content") or msg.get("reasoning_content") or ""
    usage = data.get("usage", {})
    timings = data.get("timings", {})

    prompt_ms = float(timings.get("prompt_ms", 0.0))
    predicted_ms = float(timings.get("predicted_ms", 0.0))
    predicted_n = int(timings.get("predicted_n", usage.get("completion_tokens", 0)))
    tps = (predicted_n / predicted_ms * 1000) if predicted_ms > 0 else 0.0

    return ExtractionResult(
        id=dialogue_id,
        raw_response=content,
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", predicted_n)),
        total_tokens=int(usage.get("total_tokens", 0)),
        ttft_ms=prompt_ms,
        generation_ms=predicted_ms,
        total_ms=t_total,
        tokens_per_sec=tps,
        timings=timings,
    )


async def wait_until_healthy(base_url: str = DEFAULT_BASE, timeout_s: float = 120.0) -> None:
    """Poll /health until 200 or timeout."""
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient() as c:
        while time.perf_counter() < deadline:
            try:
                r = await c.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"llama-server at {base_url} not healthy after {timeout_s}s")
