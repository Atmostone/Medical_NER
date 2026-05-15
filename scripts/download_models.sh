#!/usr/bin/env bash
# Download the 4 GGUF files used in the benchmark.
# ~18GB total. Files land in docker/models/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="$ROOT/docker/models"
mkdir -p "$MODELS_DIR"

# Use the project's uv-managed venv so the `hf` CLI is available
# (huggingface-cli was deprecated in huggingface_hub v0.26+, replaced by `hf`)
HF="uv run --project $ROOT hf"

echo ">>> Qwen3.5-9B Q4_K_M (~5.7GB)"
$HF download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf \
    --local-dir "$MODELS_DIR"

echo ">>> Qwen3.5-9B UD-Q2_K_XL (~4.1GB)"
$HF download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-UD-Q2_K_XL.gguf \
    --local-dir "$MODELS_DIR"

echo ">>> gemma-4-E4B-it Q4_K_M (~5.0GB)"
$HF download unsloth/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q4_K_M.gguf \
    --local-dir "$MODELS_DIR"

echo ">>> gemma-4-E4B-it UD-Q2_K_XL (~3.8GB)"
$HF download unsloth/gemma-4-E4B-it-GGUF gemma-4-E4B-it-UD-Q2_K_XL.gguf \
    --local-dir "$MODELS_DIR"

echo
echo "Downloaded files:"
ls -lh "$MODELS_DIR"/*.gguf
