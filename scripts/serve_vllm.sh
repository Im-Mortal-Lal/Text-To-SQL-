#!/usr/bin/env bash
# Serve a merged text-to-SQL checkpoint with vLLM's OpenAI-compatible API.
# Requires a GPU and a merged model directory from merge_adapter.py.
# This script does not benchmark. Run benchmark_api.py and keep its JSON.

set -euo pipefail

MODEL_PATH="${1:?Usage: scripts/serve_vllm.sh /path/to/merged-model}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

if ! command -v vllm >/dev/null 2>&1 && ! python -c "import vllm" >/dev/null 2>&1; then
  echo "vLLM is not installed. On a GPU machine: pip install -e '.[serve]'" >&2
  exit 1
fi

ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --dtype float16
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
)
if command -v vllm >/dev/null 2>&1; then
  exec vllm serve "${MODEL_PATH}" "${ARGS[@]}"
fi
exec python -m vllm.entrypoints.openai.api_server --model "${MODEL_PATH}" "${ARGS[@]}"
