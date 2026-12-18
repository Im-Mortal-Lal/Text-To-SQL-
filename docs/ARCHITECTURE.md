# Architecture

This document describes the Text-to-SQL QLoRA pipeline as implemented in `src/text2sql/`. All modules live in that package and run as `python -m text2sql.<module>` unless noted.

## Overview

```mermaid
flowchart TD
    subgraph S1["1. Data Preparation"]
        A1["Spider dataset"] --> A2["download_spider.py"]
        A2 --> A3["schema.py + prompts.py + hardness.py"]
        A3 --> A4["prepare_data.py"]
        A4 --> A5["train.jsonl & dev.jsonl"]
    end
    subgraph S2["2. QLoRA Fine-Tuning"]
        B1["Qwen2.5-1.5B-Instruct, 4-bit NF4"] --> B3["train_qlora.py"]
        B2["LoRA adapters"] --> B3
        A5 --> B3
        B3 --> B4["outputs/qlora/"]
    end
    subgraph S3["3. Execution-Accuracy Evaluation"]
        C1["Base model: generate_hf.py"] --> C4["sql_extract.py"]
        B4 --> C2["Fine-tuned model: generate_hf.py"]
        C2 --> C4
        C3["GPT-4o-mini (optional): generate_openai.py"] --> C4
        C4 --> C5["eval_harness.py + execute.py + sqlite_worker.py"]
        C5 --> C6["compare.py + score.py"]
        C6 --> C7["results/*.json, report.py"]
    end
    subgraph S4["4. Merge, Serving & Publishing"]
        B4 --> D1["merge_adapter.py"]
        D1 --> D2["scripts/serve_vllm.sh"]
        D2 --> D3["benchmark_api.py"]
        D1 --> D4["model_card/README.md"]
    end
```

The design principle across the code: every metric is written to a JSON file together with the command, the hardware (`hardware.describe_hardware`), the UTC time (`hardware.utc_now`), and, for evaluations, the subset size and the exact example indices. A step that cannot run (no GPU, no API key, no server) writes `"measured": false` with a reason instead of a number.

## Stage 1: Data preparation

### `download_spider.py`
Downloads the official Spider 1.0 zip from the Google Drive file linked on the Spider site (`1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J`) using `gdown`, verifies SHA-256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`, and unpacks it to `data/spider/`. A different hash stops the unpack.

### `spider.py`
Locates split files (`train_spider.json`, `train_others.json`, `dev.json`, `test.json`) and each example's SQLite file (`database/<db_id>/<db_id>.sqlite`).

### `schema.py`
- `sqlite_uri(db_path)` builds a read-only SQLite URI (`mode=ro`).
- `render_schema(db_path)` reads the `CREATE TABLE` statements from `sqlite_master`, ordered by table name, skipping internal `sqlite_` tables. SQLite stores primary keys and foreign keys in those statements, so the prompt shows the real relational schema. Ordering by name makes the prompt deterministic.

### `prompts.py`
Defines the system prompt ("You are a text-to-SQL translator for SQLite ... Return only the SQL query, with no explanation and no markdown.") and builds chat messages:
- **User turn:** `Database: <db_id>`, the rendered schema, `Question: <question>`, and `SQL:`.
- **Assistant turn:** the gold SQL, included only for training. Evaluation messages stop after the user turn so the answer never leaks into the prompt.

Training and evaluation share `build_messages`, so both see identical prompt text. The prompt version `spider-schema-v1` is recorded in every output.

### `hardness.py` and `check_hardness.py`
`eval_hardness` re-implements the component counts of the public Spider evaluator and returns easy, medium, hard, extra, or unknown. `check_hardness.py` counts labels per split and, with `--official <path to evaluation.py>`, compares them against the official implementation. The committed check found 0 mismatches on 7,000 train and 1,034 dev examples (`results/hardness_check.json`).

### `prepare_data.py`
Builds `data/processed/train.jsonl` (gold SQL in the assistant turn) and `data/processed/dev.jsonl` (prompt only). Each row stores `id`, `split`, `db_id`, `question`, `sql`, `schema`, `hardness`, `db_path`, `messages`, and `prompt_version`. `--include-train-others` optionally adds the 1,659 `train_others.json` examples; the default uses only `train_spider.json`. With `--tokenizer`, it measures real chat-template token lengths. `results/data_prep.json` records 7,000 train examples from 140 databases and 1,034 dev examples from 20 databases; train lengths p50 408, p99 2,215, max 2,352, with 82 over 2,048 and none over 4,096, which is why `max_seq_length` is 4,096.

`data/samples/train_example.json` shows one prepared row.

## Stage 2: QLoRA fine-tuning

### `train_qlora.py`
Configured by `configs/qlora_qwen25_1_5b.yaml` (defaults in the script are the same values).

1. Loads the YAML config, resolves W&B logging (`--wandb auto|online|offline|off`), and writes `outputs/qlora/run_config.json`. `--dry-run` stops here and writes `results/train_dry_run.json`.
2. Refuses to train if no CUDA GPU is visible; there is no CPU training fallback.
3. Loads `Qwen/Qwen2.5-1.5B-Instruct` with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)`.
4. Prepares the model for k-bit training and attaches LoRA adapters (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`) on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
5. Trains with TRL `SFTTrainer` on the `messages` column: 1 epoch, batch size 1 with 16 gradient-accumulation steps (effective batch 16), learning rate 2e-4, cosine schedule, warmup ratio 0.03 (converted to warmup steps), `paged_adamw_8bit`, gradient (activation) checkpointing, `max_length` 4,096, no packing, `assistant_only_loss=True`, seed 42.
6. A JSONL callback writes every log event to `outputs/qlora/train_log.jsonl`. At the end the adapter and tokenizer are saved to `outputs/qlora/` and `train_summary.json` records the resolved config, the compute dtype, the number of training examples, and the training metrics.

**Compute dtype (T4 fix).** Native bfloat16 matrix operations require NVIDIA compute capability 8.0 or higher, but newer PyTorch builds report emulated bfloat16 support on older GPUs through `torch.cuda.is_bf16_supported()`. On a T4 (compute capability 7.5) this made training fail in the backward pass with `gemm input type at::BFloat16 and output type float is only supported for CUDA devices with compute capability 8.0 or higher`. The script now decides by capability and forces the load dtype:

```python
compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
...
model = AutoModelForCausalLM.from_pretrained(
    config["model_name"],
    quantization_config=quant,
    torch_dtype=compute_dtype,
    device_map="auto",
)
```

`compute_dtype` is also used for `bnb_4bit_compute_dtype`, and the trainer runs with `fp16=True` when bfloat16 is not used.

## Stage 3: Execution-accuracy evaluation

### `eval_harness.py`
The orchestrator. For each selected dev index it renders the schema (cached per database), builds the evaluation prompt, gets a completion from one backend, and scores it.

| Backend | What it returns | Purpose |
| --- | --- | --- |
| `gold` | the gold SQL | self-check: should score 100% |
| `constant` | `--constant-sql` (default `SELECT 1`) | self-check: should score near 0% |
| `hf` | local Hugging Face model, optionally with `--adapter` | base and fine-tuned evaluation |
| `openai` | OpenAI-compatible chat API | GPT-4o-mini baseline, or a local vLLM server via `--base-url` |

Subset selection: `--limit N` draws a seeded random sample (`--seed`, default 42); `--limit 0` uses the full split. `--indices-from <summary.json>` reuses the indices of an earlier run so every model is scored on the same questions. Each run writes `<output>.json` plus per-example rows in `<output>.json.predictions.jsonl` (git-ignored).

### `generate_hf.py`
`HFGenerator` applies the chat template with a generation prompt and decodes greedily (`do_sample=False`, default `max_new_tokens=256`). With `--load-in-4bit` it loads NF4 on a CUDA GPU; otherwise it uses float16 on GPU or a CPU dtype for smoke tests. A LoRA adapter is attached with `PeftModel.from_pretrained`.

### `generate_openai.py`
`OpenAIGenerator` calls `chat.completions` with `temperature=0`. `openai_available` refuses to call the official OpenAI API when `OPENAI_API_KEY` is unset, and the harness then records the baseline as not measured.

### `sql_extract.py`
`extract_sql` unwraps markdown fences, strips comments while respecting quotes, finds the first `SELECT` or `WITH`, splits on semicolons outside quotes, and returns the first statement only if it starts with `SELECT` or `WITH`. Writes, DDL, and `PRAGMA` are rejected before reaching SQLite.

### `execute.py` and `sqlite_worker.py`
`SqliteExecutor` keeps one child process running `sqlite_worker.py` and talks to it with one JSON request per line. The worker opens the database read-only, sets `PRAGMA query_only = ON`, and uses a progress handler to abort queries after `timeout_s` (default 5 s). The parent also kills an unresponsive worker. Results over 100,000 rows are marked truncated. The worker decodes text as UTF-8 and falls back to Latin-1, because some Spider dev cells are Latin-1.

### `compare.py` and `score.py`
- `result_sets_equal`: multiset comparison of rows; order-sensitive only when `gold_requires_order` finds `ORDER BY` in the outer gold statement (subquery `ORDER BY` is ignored). Integers and floats share a numeric key rounded to 6 decimals; strings are never coerced to numbers.
- `exact_match` / `normalize_sql`: comment removal, one trailing semicolon removed, whitespace collapsed, lowercased.
- `score_prediction` runs gold and predicted SQL and returns execution and exact match flags plus error, timeout, and truncation details.
- `summarize` aggregates accuracy overall and by hardness, and counts gold errors, prediction errors, timeouts, missing SQL, and truncated results.

### `report.py`
Prints a Markdown table of every `results/*.json` file that has a `measured` field. Files with `"measured": false` are shown as "not yet measured" with the reason.

### Supporting modules
- `hardware.py`: platform, Python version, CPU, and GPU description for result files.
- `gpu_check.py`: records whether a CUDA GPU is visible.
- `cpu_smoke.py`: a few CPU generations to confirm the prompt path runs; not a dev accuracy.

## Stage 4: Merge, serving, and publishing

### `merge_adapter.py`
Loads the base model in float16 on CPU, applies the adapter with `PeftModel`, calls `merge_and_unload()`, and saves standalone safetensors plus the tokenizer to the output directory. It uploads nothing.

### `scripts/serve_vllm.sh`
Starts vLLM's OpenAI-compatible server for a merged model directory: `--dtype float16`, `--max-model-len` (default 4096), `--gpu-memory-utilization` (default 0.90), host `127.0.0.1`, port `8000`, all overridable by environment variables.

### `benchmark_api.py`
Sends chat requests (built from `data/processed/dev.jsonl` prompts, or a built-in demo prompt) to `/chat/completions` with configurable `--num-requests`, `--concurrency`, and `--max-tokens`. It records client-side latency (p50, p95, mean) and computes tokens/s from `usage.completion_tokens`; if the server omits usage, tokens/s stays unmeasured. If the server cannot be reached, it writes `"measured": false`.

The served model can also be scored for accuracy with `eval_harness.py --backend openai --base-url http://127.0.0.1:8000/v1`.

### `model_card/README.md`
The Hugging Face model card, filled with the measured 100-question results and "Not yet measured" for the rest.

## Tests

`tests/` covers SQL extraction, result-set comparison and normalization, execution with timeouts, hardness labels, prompt and schema rendering, the report, and the OpenAI key gate. Run with `python -m pytest` (30 tests).
