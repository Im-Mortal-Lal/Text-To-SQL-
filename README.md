# Text-to-SQL with QLoRA on Spider (Qwen2.5-1.5B-Instruct)

Fine-tune **`Qwen/Qwen2.5-1.5B-Instruct`** with **4-bit QLoRA** on the **Spider** text-to-SQL training split, then measure the result with an **execution-based evaluation harness** that runs predicted and gold SQL on the real Spider SQLite databases.

On a seeded **100-question subset of the 1,034-question Spider dev set**, one epoch of QLoRA on a single Colab **T4 GPU** raised execution accuracy from **44.00%** (base model) to **63.00%** (fine-tuned), a gain of **+19.00 percentage points**.

> **Integrity note.** Every number in this repository comes from a JSON file written by the code, or from the Colab run's results table produced by `python -m text2sql.report`. Accuracy or serving figures written before this project was run are **not** results of this repository. Anything not listed as measured below is **not yet measured**.

---

## Highlights

- **Schema-grounded prompts.** Each prompt contains the database's real SQLite `CREATE TABLE` statements (primary keys and foreign keys included), rendered deterministically by `schema.py`, plus the question. Prompt version: `spider-schema-v1`.
- **Memory-efficient fine-tuning.** 4-bit NF4 quantization with double quantization (bitsandbytes), LoRA rank 16 / alpha 32 on all attention and MLP projections, assistant-only loss, gradient checkpointing, and `paged_adamw_8bit`, sized for a 16 GB T4.
- **T4-safe precision.** Training picks `float16` on GPUs below compute capability 8.0 (such as the T4) and `bfloat16` otherwise, and forces that dtype when loading the model.
- **Execution accuracy, not string matching.** `eval_harness.py` executes the predicted and gold SQL read-only in an isolated worker process with timeouts, and compares result tables as multisets.
- **Self-checked scorer.** On all 1,034 dev questions the harness scores gold SQL at 100% and a constant `SELECT 1` at 1.06%, which shows the metric responds correctly.
- **Reproducible records.** Every run writes JSON with the command, hardware, UTC time, subset size, and evaluated indices. Base and fine-tuned runs share the same question indices via `--indices-from`.
- **Serving path.** `merge_adapter.py` folds the LoRA adapter into standalone float16 weights for vLLM (`scripts/serve_vllm.sh`), and `benchmark_api.py` measures throughput and latency.

## Architecture

```mermaid
flowchart TD
    subgraph S1["1. Data Preparation"]
        A1["Spider dataset<br/>7,000 train / 1,034 dev<br/>SQLite databases"] --> A2["download_spider.py<br/>SHA-256 checked download"]
        A2 --> A3["schema.py + prompts.py + hardness.py<br/>SQLite DDL, chat template, hardness labels"]
        A3 --> A4["prepare_data.py"]
        A4 --> A5["data/processed/train.jsonl & dev.jsonl"]
    end

    subgraph S2["2. QLoRA Fine-Tuning (T4 GPU)"]
        B1["Qwen2.5-1.5B-Instruct<br/>frozen 4-bit NF4 (bitsandbytes)"] --> B3["train_qlora.py<br/>TRL SFTTrainer, assistant-only loss<br/>paged_adamw_8bit"]
        B2["LoRA adapters<br/>r=16, alpha=32<br/>q/k/v/o + gate/up/down proj"] --> B3
        A5 --> B3
        B3 --> B4["outputs/qlora/<br/>LoRA adapter, train_log.jsonl, train_summary.json<br/>(optional W&B)"]
    end

    subgraph S3["3. Execution-Accuracy Evaluation"]
        C1["Base model<br/>generate_hf.py"] --> C4["sql_extract.py<br/>clean predicted SQL"]
        B4 --> C2["Fine-tuned model<br/>generate_hf.py + adapter"]
        C2 --> C4
        C3["GPT-4o-mini (optional)<br/>generate_openai.py"] --> C4
        C4 --> C5["eval_harness.py + execute.py + sqlite_worker.py<br/>run predicted vs. gold SQL on Spider SQLite DBs"]
        C5 --> C6["compare.py + score.py<br/>execution accuracy by hardness"]
        C6 --> C7["results/*.json<br/>summary table via report.py"]
    end

    subgraph S4["4. Merge, Serving & Publishing"]
        B4 --> D1["merge_adapter.py<br/>merged float16 weights"]
        D1 --> D2["scripts/serve_vllm.sh<br/>vLLM OpenAI-compatible server"]
        D2 --> D3["benchmark_api.py<br/>tokens/s & p50 latency"]
        D1 --> D4["model_card/README.md<br/>Hugging Face Hub"]
    end
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a module-by-module walkthrough.

## Results

### Model evaluation (Colab T4, 2026-12-18)

Both models were scored on the **same seeded 100 dev questions** (`EVAL_LIMIT = 100`, seed 42; the fine-tuned run reused the base run's indices).

| Model | Execution accuracy | Normalized exact match | Subset | Date (UTC) | Source |
| --- | --- | --- | --- | --- | --- |
| Base `Qwen/Qwen2.5-1.5B-Instruct` | **44.00%** | **5.00%** | 100 of 1,034 dev | 2026-12-18 12:20 UTC | `results/base_dev.json` (Colab run) |
| QLoRA fine-tuned, 1 epoch | **63.00%** | **38.00%** | same 100 of 1,034 dev | 2026-12-18 12:27 UTC | `results/finetuned_dev.json` (Colab run) |
| **Change** | **+19.00 pp** | **+33.00 pp** | | | |

A 100-question subset is not the full dev score. The full 1,034-question evaluation is **not yet measured**.

> The two model-eval JSON files were written in the Colab runtime. If you downloaded them, commit them under `results/` before pushing so the table can be regenerated with `python -m text2sql.report`.

### Dataset and harness checks (committed in `results/`)

| Check | Value | Subset | File |
| --- | --- | --- | --- |
| Data preparation | 7,000 train examples (140 databases, 0 missing); 1,034 dev examples (20 databases, 0 missing) | 7,000 / 1,034 | `results/data_prep.json` |
| Train token lengths (Qwen2.5 chat template) | p50 408, p90 1,131, p99 2,215, max 2,352; 82 sequences over 2,048 tokens, 0 over 4,096 (so `max_seq_length` is 4,096) | 7,000 | `results/data_prep.json` |
| Spider hardness labels | 0 mismatches against the official Spider `eval_hardness` | 7,000 train, 1,034 dev | `results/hardness_check.json` |
| Harness self-check, gold SQL as prediction | 100.00% execution accuracy, 100.00% exact match, 0 gold errors | 1,034 of 1,034 dev | `results/harness_self_check_gold.json` |
| Harness self-check, constant `SELECT 1` | 1.06% execution accuracy (11/1,034), 0.00% exact match | 1,034 of 1,034 dev | `results/harness_self_check_constant.json` |
| Unit tests | 30 passed on CPU (`python -m pytest`) | | `tests/` |

### Not yet measured

| Item | Status | Why |
| --- | --- | --- |
| Full Spider dev evaluation (base vs. fine-tuned) | **Not yet measured** | Only the 100-question subset has been run. Set `EVAL_LIMIT = 0` to run all 1,034 questions. |
| GPT-4o-mini hosted baseline | **Not yet measured** | `OPENAI_API_KEY` was not set, so the API was never called (`results/hosted_baseline.json` records `"measured": false`). |
| vLLM throughput and p50 latency | **Not yet measured** | No vLLM server was benchmarked (`results/benchmark.json` records `"measured": false`). |
| Training loss | Not reported here | The Colab training summary (`outputs/qlora/train_summary.json`) is not part of this repository copy. |
| Hugging Face Hub upload | Not done | This repository never uploads anything. |

## Repository structure

```
text2sql-qlora/
├── README.md
├── LICENSE                          # MIT
├── Makefile                         # test, prepare, self-check, train, eval-base, report
├── pyproject.toml                   # package metadata and extras: train, serve, openai, dev
├── requirements.txt
├── .env.example                     # optional WANDB_API_KEY / OPENAI_API_KEY / HF_TOKEN
├── configs/
│   └── qlora_qwen25_1_5b.yaml       # QLoRA hyperparameters
├── data/
│   └── samples/                     # one real prepared training example
├── docs/
│   ├── ARCHITECTURE.md
│   ├── TRAINING_AND_EVAL.md
│   └── SERVING_AND_BENCHMARK.md
├── model_card/
│   └── README.md                    # Hugging Face model card
├── notebooks/
│   ├── colab_t4_qlora.ipynb         # Colab T4 run (eval default: 100 dev questions)
│   └── colab_run_from_zip.ipynb     # same run from an uploaded zip (eval default: full dev)
├── results/                         # JSON records written by real runs
├── scripts/
│   └── serve_vllm.sh
├── src/text2sql/                    # pipeline modules (see docs/ARCHITECTURE.md)
└── tests/                           # CPU unit tests
```

`data/spider/`, `data/processed/`, and `outputs/` are created at run time and are git-ignored.

## Quickstart

### 1. Local install (CPU is enough for data prep, tests, and harness self-checks)

Requires Python 3.10 or newer.

```bash
git clone https://github.com/<your-username>/text2sql-qlora.git
cd text2sql-qlora
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install gdown        # Spider download

python -m pytest
python -m text2sql.download_spider --dest data/spider
python -m text2sql.prepare_data --spider-dir data/spider --out-dir data/processed \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct --stats-out results/data_prep.json
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend gold \
  --output results/harness_self_check_gold.json
```

### 2. Train and evaluate on a Colab T4 GPU

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/colab_t4_qlora.ipynb` (**File → Upload notebook**).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Push this repository to GitHub first and set `REPO_URL` in the notebook to your repository URL (or clone it into the runtime).
4. Choose **Runtime → Run all**. The notebook downloads Spider, prepares the data, trains one epoch of QLoRA, and evaluates the base and fine-tuned models on the same 100 dev questions.
5. For the full dev set, set `EVAL_LIMIT = 0` in the evaluation cell.
6. Download `results/` and `outputs/qlora/` before the runtime disconnects.

The training code already contains the T4 `float16` fix. Details: [docs/TRAINING_AND_EVAL.md](docs/TRAINING_AND_EVAL.md).

On a GPU machine directly:

```bash
pip install -e ".[train]"     # keeps the existing CUDA build of torch
python -m text2sql.train_qlora --config configs/qlora_qwen25_1_5b.yaml
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend hf \
  --model Qwen/Qwen2.5-1.5B-Instruct --load-in-4bit --limit 100 --seed 42 \
  --output results/base_dev.json
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend hf \
  --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/qlora --load-in-4bit \
  --indices-from results/base_dev.json --output results/finetuned_dev.json
```

Omit `--limit 100` (or pass `--limit 0`) for all 1,034 dev questions.

### 3. Merge, serve with vLLM, and benchmark

```bash
pip install -e ".[serve]"
python -m text2sql.merge_adapter --adapter outputs/qlora --out outputs/merged
bash scripts/serve_vllm.sh outputs/merged          # terminal 1
python -m text2sql.benchmark_api --base-url http://127.0.0.1:8000/v1 \
  --model outputs/merged --prompts data/processed/dev.jsonl \
  --num-requests 100 --concurrency 1 --output results/benchmark.json   # terminal 2
```

Details: [docs/SERVING_AND_BENCHMARK.md](docs/SERVING_AND_BENCHMARK.md).

### 4. Regenerate the results table

```bash
python -m text2sql.report --results-dir results
```

## How the score works

- **Execution accuracy.** The first `SELECT` or `WITH` statement is extracted from the model's output. It and the gold SQL run read-only on the example's SQLite file, and the result tables are compared as multisets (duplicates count). Integers and floats compare numerically (`1` equals `1.0`, rounded to 6 decimals); strings are not coerced to numbers. Row order is ignored unless the outer gold query has `ORDER BY`. Timeouts, SQL errors, missing statements, and truncated results count as incorrect.
- **Normalized exact match.** A separate string check: strip comments, drop one trailing semicolon, collapse whitespace, lowercase. It is not the official Spider exact-set-match metric.
- **Hardness.** easy / medium / hard / extra labels describe the gold query and follow the public Spider evaluator.
- This harness uses the original Spider dev SQLite files. It is not [Spider test-suite accuracy](https://arxiv.org/abs/2010.02840), which reruns queries on perturbed databases.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): pipeline stages and every module
- [docs/TRAINING_AND_EVAL.md](docs/TRAINING_AND_EVAL.md): data prep, Colab T4 training, the fp16 fix, evaluation, W&B, results
- [docs/SERVING_AND_BENCHMARK.md](docs/SERVING_AND_BENCHMARK.md): merging, vLLM serving, benchmarking, Hugging Face Hub publishing
- [model_card/README.md](model_card/README.md): model card with the measured results

## Data and licenses

- **Code:** [MIT](LICENSE).
- **Spider** (Yu et al., EMNLP 2018): CC BY-SA 4.0. Downloaded by `download_spider.py` from the official zip (SHA-256 checked) and not redistributed here.
- **Qwen2.5-1.5B-Instruct:** Apache 2.0.
