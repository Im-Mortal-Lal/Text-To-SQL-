# Serving and Benchmarking Guide

How to merge the trained LoRA adapter, serve it with vLLM, benchmark throughput and latency, and publish to the Hugging Face Hub.

**Current status:** vLLM throughput and p50 latency are **not yet measured**. The committed `results/benchmark.json` records `"measured": false` because no server was reachable. Any serving numbers must come from a completed benchmark run.

## 1. Prerequisites

- A trained adapter in `outputs/qlora/` (must contain `adapter_config.json`). Download it from Colab if you trained there.
- For merging: `pip install -e ".[train]"` (needs `transformers` and `peft`). Merging runs on CPU and needs roughly 3 GB of RAM for the 1.5B model.
- For serving: a CUDA GPU and `pip install -e ".[serve]"` (vLLM). vLLM may install its own pinned PyTorch build, so prefer a fresh runtime or environment separate from training.

## 2. Merge the adapter

```bash
python -m text2sql.merge_adapter --adapter outputs/qlora --out outputs/merged
```

`merge_adapter.py` loads `Qwen/Qwen2.5-1.5B-Instruct` in float16 on CPU (`--base-model` to change it), attaches the adapter, calls `merge_and_unload()`, and saves safetensors weights plus the tokenizer to `outputs/merged/`. Nothing is uploaded.

## 3. Serve with vLLM

Terminal 1:

```bash
bash scripts/serve_vllm.sh outputs/merged
```

The script starts vLLM's OpenAI-compatible API. Defaults: host `127.0.0.1`, port `8000`, `--dtype float16`, `--max-model-len 4096`, `--gpu-memory-utilization 0.90`. Override with environment variables, for example:

```bash
PORT=8001 MAX_MODEL_LEN=2048 bash scripts/serve_vllm.sh outputs/merged
```

Wait until the server reports that it is ready, then check it:

```bash
curl http://127.0.0.1:8000/v1/models
```

The served model name is the path you passed (`outputs/merged`) unless you configure otherwise.

## 4. Benchmark

Terminal 2:

```bash
python -m text2sql.benchmark_api --base-url http://127.0.0.1:8000/v1 \
  --model outputs/merged --prompts data/processed/dev.jsonl \
  --num-requests 100 --concurrency 1 --max-tokens 128 \
  --output results/benchmark.json
```

What is measured:
- **Latency**: client-side wall time per request; p50, p95, and mean in milliseconds.
- **Throughput**: total `usage.completion_tokens` divided by total wall-clock seconds. If the server does not return usage, tokens/s is left unmeasured.
- If no request succeeds, the file records `"measured": false` with the connection error.

SQL completions are short, so latency is sensitive to overhead. Compare runs only when the prompt file, `--num-requests`, `--concurrency`, and `--max-tokens` are the same, and report the GPU used.

`notebooks/colab_run_from_zip.ipynb` includes an optional vLLM cell (`RUN_VLLM_BENCHMARK = True`) that installs vLLM, starts the server, waits for it, and runs the benchmark.

## 5. Accuracy of the served model (optional)

The same harness can score the vLLM server through its OpenAI-compatible API:

```bash
pip install -e ".[openai]"
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend openai \
  --base-url http://127.0.0.1:8000/v1 --model outputs/merged \
  --indices-from results/base_dev.json --output results/served_dev.json
```

A local server does not need a real API key. Use `--indices-from` so the served model is scored on the same questions as the base and fine-tuned runs.

## 6. Publish to the Hugging Face Hub

Publishing is manual; this repository never uploads anything.

1. Finish training and evaluation, and download `outputs/qlora/` (and `outputs/merged/` if merged).
2. Update `model_card/README.md`: it already lists the measured 100-question results. Add full-dev, baseline, or serving numbers only after those runs produce JSON, and replace the matching "Not yet measured" lines.
3. Log in and upload with the Hugging Face CLI (`pip install -U huggingface_hub`), using a token with write access:

```bash
hf auth login
hf upload <your-username>/qwen2.5-1.5b-spider-qlora outputs/qlora . --repo-type model
hf upload <your-username>/qwen2.5-1.5b-spider-qlora model_card/README.md README.md --repo-type model
```

To publish merged weights instead, upload `outputs/merged/` to its own repository and say in the card that it is the merged model.

4. Check the model page: the card should show the base model, the Spider dataset, the 100-of-1,034 subset size next to each score, and "Not yet measured" for anything not run.
