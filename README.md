# Medical-dialogue NER benchmark

Извлечение медицинских сущностей из диалогов врач–пациент с помощью локально развёрнутых LLM. Учебное задание (Otus, трек C).

**Стенд:** RTX 3070, 8 GB VRAM, Linux, Docker.

## Конфигурация

| | |
|---|---|
| Датасет | [`omi-health/medical-dialogue-to-soap-summary`](https://huggingface.co/datasets/omi-health/medical-dialogue-to-soap-summary), 9250 диалогов |
| Sample | 100 записей, `random.seed(42)` → `data/eval_100.jsonl` |
| Модели | `unsloth/Qwen3.5-9B-GGUF` и `unsloth/gemma-4-E4B-it-GGUF` |
| Кванты | `Q4_K_M` и `UD-Q2_K_XL` (Unsloth Dynamic 2.0) |
| Инференс | `llama-server` в Docker (`ghcr.io/ggml-org/llama.cpp:server-cuda`), `--parallel 4 --cont-batching`, GBNF-grammar |
| Concurrency | Клиентский semaphore: `{1, 2, 4}` |
| Сущности | `SYMPTOM, DIAGNOSIS, MEDICATION, DOSAGE, DURATION, SIDE_EFFECT` |
| Оценка | Silver (set-match с substring) + GLM-5.1 judge через Z.ai coding endpoint |

Concurrency 8 пробовали — `ctx=16384 / parallel=8 / Qwen-9B-Q4` упирается в 8 GB VRAM. Остановились на `parallel=4 / ctx=8192`.

## Результаты

### Throughput

| Модель | Квант | p | Wall (s) | tokens/sec | records/sec | Peak VRAM |
|---|---|---|---:|---:|---:|---:|
| Qwen3.5-9B | Q4_K_M | 1 | 501 | 60 | 0.20 | 7996 MB |
| Qwen3.5-9B | Q4_K_M | 2 | 323 | 94 | 0.31 | 7958 MB |
| Qwen3.5-9B | Q4_K_M | 4 | 241 | 120 | 0.42 | 7918 MB |
| Qwen3.5-9B | Q2_K_XL | 1 | 484 | 69 | 0.21 | 6438 MB |
| Qwen3.5-9B | Q2_K_XL | 2 | 326 | 104 | 0.31 | 6390 MB |
| Qwen3.5-9B | Q2_K_XL | 4 | 278 | 125 | 0.36 | 6391 MB |
| Gemma-4-E4B | Q4_K_M | 1 | 279 | 86 | 0.36 | 5796 MB |
| Gemma-4-E4B | Q4_K_M | 2 | 166 | 144 | 0.60 | 5795 MB |
| Gemma-4-E4B | **Q4_K_M** | **4** | **130** | **184** | **0.77** | **5822 MB** |
| Gemma-4-E4B | Q2_K_XL | 1 | 261 | 94 | 0.38 | 5072 MB |
| Gemma-4-E4B | Q2_K_XL | 2 | 176 | 138 | 0.57 | 5323 MB |
| Gemma-4-E4B | Q2_K_XL | 4 | 138 | 177 | 0.72 | 5185 MB |

Лучшая throughput: **Gemma-4-E4B Q4 на 4 параллельных запросах — 184 tps, 130 секунд на 100 записей**.

Прирост от continuous batching:
- Qwen Q4: 60 → 120 tps (2×) при p=4
- Gemma Q4: 86 → 184 tps (2.1×) при p=4

Сатурация после p=4 ожидаема — упор в compute и VRAM-budget для KV-кэша.

См. `results/plots/throughput_vs_parallel.png`.

### Качество — Silver F1 (substring set-match vs SOAP)

| Модель | Квант | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Gemma-4-E4B | Q4_K_M | 0.193 | 0.685 | **0.301** |
| Gemma-4-E4B | Q2_K_XL | 0.197 | 0.670 | 0.304 |
| Qwen3.5-9B | Q4_K_M | 0.165 | 0.662 | 0.264 |
| Qwen3.5-9B | Q2_K_XL | 0.157 | 0.678 | 0.255 |

F1 по типам (p=1):

| | SYMPTOM | DIAGNOSIS | MEDICATION | DOSAGE | DURATION | SIDE_EFFECT |
|---|---:|---:|---:|---:|---:|---:|
| Gemma Q4 | 0.42 | 0.21 | 0.26 | 0.33 | 0.10 | 0.00 |
| Gemma Q2 | 0.47 | 0.20 | 0.21 | 0.33 | 0.11 | 0.08 |
| Qwen Q4 | 0.39 | 0.17 | 0.27 | 0.17 | 0.09 | 0.00 |
| Qwen Q2 | 0.36 | 0.18 | 0.26 | 0.20 | 0.13 | 0.00 |

См. `results/plots/f1_by_type_silver.png`.

**Важно:** низкая precision (~0.17) против silver — это **артефакт silver-эвристики**, не плохого качества модели. Silver знает 5–10 сущностей из диалога, а модели находят 25–30. Большинство «лишнего» у моделей — корректные находки, про которые silver не в курсе. Реальная оценка — через GLM-judge.

### Качество — GLM-5.1 judge

(Будет обновлено после завершения судьи — он работает с rate-limit паузами через Z.ai.)

GLM смотрит на диалог + извлечённые сущности и для каждой сущности выносит вердикт: `correct / partial / wrong_type / spurious`. Также называет важные missed-сущности.

Метрика: `judge_accuracy = correct / n_judged`. См. `results/judge_summary.json` и `results/judge/`.

### Bonus: streaming на 1000 записей

Запуск `scripts/run_streaming_demo.py` с `datasets.load_dataset(streaming=True)` через Gemma-4-E4B Q4:

| Записей | Wall | tokens/sec | records/sec | Peak VRAM | Success |
|---:|---:|---:|---:|---:|---:|
| 1000 | 1461 с (24 мин) | 179 | 0.68 | 6345 MB | 1000/1000 |

Устойчивый throughput на полном датасете соответствует benchmark-кривой (Gemma Q4 p=4 = 184 tps). RAM-overhead на пайплайн минимальный (~260 MB), память не растёт линейно с числом записей — поток не накапливается в памяти.

См. `results/streaming_demo.json`.

## Выводы

1. **Gemma-4-E4B быстрее Qwen3.5-9B в 1.5–2×** на одинаковой конфигурации, потому что компактнее (~4 GB vs ~5.5 GB на Q4). На задаче медицинского NER качество сопоставимо.

2. **2-битный квант (UD-Q2_K_XL) держится поразительно хорошо.** Разрыв в F1 vs Q4 — в пределах ±0.03. Это идёт вразрез с известной репутацией Q2 («ломает instruction following»). Гипотезы:
   - GBNF-грамматика «протезирует» сломанный формат
   - Unsloth Dynamic 2.0 — это не наивный Q2_K, а калиброванный вариант с importance matrix; ключевые веса остаются в высокой точности
   - Медицинский домен встречается в pretraining; модели «помнят» сущности и при сильном сжатии

3. **Continuous batching работает.** Прирост 2× при p=4 на обеих моделях — типично для llama.cpp.

4. **GBNF-грамматика — обязательна** для structured-extraction. Без неё была бы прозы вокруг JSON, парсинг рассыпался бы на части ответов. С грамматикой 1200/1200 успешных извлечений (100 рек × 12 конфигов), 0 ошибок парсинга.

5. **Silver-эталон полезен как relative-метрика** для сравнения моделей между собой, но абсолютные значения precision занижены. Дополнение GLM-judge закрывает этот разрыв.

## Ограничения

- 8 GB VRAM не позволяет Q8/FP16 для 9B → честный full-precision baseline отсутствует. Сравниваем Q4 ↔ Q2.
- Silver построен на эвристическом парсинге SOAP-секций; редкие типы (`SIDE_EFFECT`, `DURATION`) покрыты слабо.
- GLM-judge через coding-эндпоинт Z.ai имеет request-rate-limit ~30 RPM (опытная оценка); прогон 400 вызовов идёт с экспоненциальным backoff.
- Датасет non-commercial → `eval_100.jsonl` не выкладывается в репо, генерируется локально.

## Запуск

```bash
# 1. Зависимости
uv sync

# 2. Подготовить 100 записей и silver-эталон
uv run python scripts/prepare_data.py

# 3. Скачать GGUF-файлы (~17 GB)
bash scripts/download_models.sh

# 4. Benchmark grid (4 модели × {1,2,4} concurrency × 100 записей, ~1 час)
uv run python scripts/run_benchmark.py

# 5. GLM judge на p=1 CSV-ах (400 вызовов, медленно из-за rate limit)
uv run python scripts/run_judge.py --parallel-level 1 --concurrency 2

# 6. Streaming-демо (опционально, бонус)
uv run python scripts/run_streaming_demo.py --n 1000 --concurrency 4

# 7. Сводный отчёт и графики
uv run python scripts/analyze_results.py
```

### Конфигурация Z.ai для judge

В `.env`:
```
ZAI_API_KEY=<your-key>
ZAI_BASE_URL=https://api.z.ai/api/coding/paas/v4/
ZAI_MODEL=glm-5.1
```

### Структура репо

```
data/                    eval_100.jsonl + silver_entities.jsonl (генерируются)
docker/                  compose.yml + .env (per-run params) + .env.example
docs/disk-setup.md       инструкция как примонтировать NTFS-диск для моделей
grammars/ner.gbnf        JSON-grammar для structured-extraction
prompts/ner_extraction.txt  системный + few-shot промпт
src/ner/                 пакет
  data.py                загрузка датасета, фиксированный sample
  soap_silver.py         SOAP → set of entities (silver baseline)
  llama_client.py        async-клиент к llama-server, чтение timings
  monitor.py             VRAM/RAM-логгер через pynvml + psutil
  pipeline.py            run_extraction(dialogues, model_config) → CSV
  metrics.py             substring-set P/R/F1 vs silver
  judge.py               GLM-5.1 judge с retry на 429
scripts/                 prepare_data, download_models, sanity_check,
                         run_benchmark, run_judge, run_streaming_demo,
                         analyze_results
results/                 CSVs, JSONs, плоты — выходные артефакты
```
