"""GLM-5.1 as judge for extracted entities, via Z.ai OpenAI-compatible API."""
from __future__ import annotations

import asyncio
import json
import os
import random
from dataclasses import dataclass

from openai import AsyncOpenAI, RateLimitError, APIError


JUDGE_SYSTEM = """You are a senior medical NER evaluator. Given a doctor-patient
dialogue and a list of entities a smaller model extracted, you score each
extracted entity and list any clearly missed important entities.

For each extracted entity, decide:
- "correct": the span is a real entity of the stated type, well-formed
- "wrong_type": real span but the type label is wrong
- "spurious": not actually an entity, or hallucinated text not in the dialogue
- "partial": close but span is too narrow/too wide

Also list important entities the model MISSED — limit to clearly important ones
(don't be exhaustive). For each missed entity provide its type and the text span
from the dialogue.

Return ONLY a JSON object with this exact shape:
{
  "verdicts": [
    {"index": 0, "verdict": "correct"},
    {"index": 1, "verdict": "spurious"},
    ...
  ],
  "missed": [
    {"type": "SYMPTOM", "text": "..."},
    ...
  ]
}

Where `index` is the 0-based position in the input "extracted" array. Do not
emit prose, markdown, or code fences — only the JSON object.
"""

@dataclass
class JudgeResult:
    record_id: int
    verdicts: list[dict]
    missed: list[dict]
    error: str = ""


def _build_user_msg(dialogue: str, entities: list[dict]) -> str:
    return (
        "DIALOGUE:\n" + dialogue.strip() + "\n\n"
        + "EXTRACTED ENTITIES (0-indexed):\n"
        + json.dumps(entities, ensure_ascii=False, indent=2)
        + "\n\nJSON:"
    )


async def judge_one(
    client: AsyncOpenAI,
    record_id: int,
    dialogue: str,
    entities: list[dict],
    *,
    model: str = "glm-5.1",
    max_retries: int = 6,
) -> JudgeResult:
    if not entities:
        return JudgeResult(record_id=record_id, verdicts=[], missed=[])
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": _build_user_msg(dialogue, entities)},
                ],
                temperature=0.0,
                max_tokens=1500,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content or ""
            data = json.loads(content)
            return JudgeResult(
                record_id=record_id,
                verdicts=data.get("verdicts", []) or [],
                missed=data.get("missed", []) or [],
            )
        except (RateLimitError, APIError) as e:
            last_err = f"{type(e).__name__}: {e}"
            # exponential backoff with jitter, longer for 429
            base = 4.0 if isinstance(e, RateLimitError) else 1.5
            await asyncio.sleep(base * (2 ** attempt) + random.random())
            continue
        except json.JSONDecodeError as e:
            last_err = f"JSONDecodeError: {e}"
            # empty/malformed body → retry
            await asyncio.sleep(1.0 + random.random())
            continue
        except Exception as e:  # noqa: BLE001
            return JudgeResult(
                record_id=record_id, verdicts=[], missed=[],
                error=f"{type(e).__name__}: {e}",
            )
    return JudgeResult(record_id=record_id, verdicts=[], missed=[], error=last_err)


def make_client() -> AsyncOpenAI:
    api_key = os.environ["ZAI_API_KEY"]
    base_url = os.environ.get("ZAI_BASE_URL", "https://api.z.ai/api/coding/paas/v4/")
    return AsyncOpenAI(api_key=api_key, base_url=base_url)
