# Text-to-SQL with QLoRA on Spider

Fine-tuning `Qwen/Qwen2.5-1.5B-Instruct` with 4-bit QLoRA on the Spider text-to-SQL dataset and evaluating predictions by executing them against the Spider SQLite databases.

On a 100-question seeded subset of the Spider dev split (1,034 questions total), 1 epoch of QLoRA on a single Colab T4 GPU improved execution accuracy from 44.00% to 63.00% (+19.00 points) and normalized exact match from 5.00% to 38.00% (+33.00 points).

## Tech Stack

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Fine-tuning:** PyTorch, Hugging Face `transformers`, `peft` (LoRA r=16, alpha=32), `trl` (`SFTTrainer`), `bitsandbytes` (4-bit NF4 + double quantization, `paged_adamw_8bit`)
- **Dataset & execution:** Spider (7,000 train / 1,034 dev), SQLite3 (read-only isolated worker with timeouts)
- **Serving & benchmarking:** vLLM (OpenAI-compatible server), custom async/HTTP benchmark client
- **Tracking & testing:** Local JSONL logs (optional Weights & Biases), `pytest`
- **Compute:** Google Colab T4 (16 GB VRAM, `float16`)

## Results

Evaluated on the same 100 Spider dev questions (Colab T4, Dec 18, 2026):

| Model | Execution Accuracy | Normalized Exact Match | Subset |
| --- | ---: | ---: | --- |
| Base `Qwen2.5-1.5B-Instruct` | 44.00% | 5.00% | 100 / 1,034 |
| QLoRA Fine-Tuned (1 epoch) | 63.00% | 38.00% | 100 / 1,034 |
| Delta | +19.00 pp | +33.00 pp | same indices |

Sanity checks on the full dataset (`results/`):
- **Data prep:** 7,000 train examples (140 DBs) and 1,034 dev examples (20 DBs). Train token lengths under Qwen2.5's chat template: p50 = 408, p99 = 2,215, max = 2,352 (none exceed `max_seq_length = 4096`).
- **Hardness labels:** 0 mismatches against the official Spider hardness script across all 7,000 train and 1,034 dev examples.
- **Eval harness checks (full 1,034 dev):** gold SQL scores 100.00% execution / 100.00% exact match; constant `SELECT 1` scores 1.06% execution / 0.00% exact match.

Not yet run:
- Full 1,034-question dev evaluation (`EVAL_LIMIT = 0`)
- GPT-4o-mini hosted baseline (`OPENAI_API_KEY` not set)
- vLLM throughput and p50 latency benchmark
- Hugging Face Hub model upload

Note: Copy your Colab `results/base_dev.json` and `results/finetuned_dev.json` into `results/` if you want `python -m text2sql.report` to regenerate the full table locally.

## Architecture

```mermaid
flowchart TD
    subgraph S1["1. Data Preparation"]
        A1["Spider dataset<br/>7,000 train / 1,034 dev<br/>SQLite databases"] --> A2["download_spider.py"]
        A2 --> A3["schema.py + prompts.py + hardness.py<br/>SQLite DDL, chat template, hardness labels"]
        A3 --> A4["prepare_data.py"]
        A4 --> A5["data/processed/train.jsonl & dev.jsonl"]
    end

    subgraph S2["2. QLoRA Fine-Tuning (T4 GPU)"]
        B1["Qwen2.5-1.5B-Instruct<br/>4-bit NF4 (bitsandbytes)"] --> B3["train_qlora.py<br/>TRL SFTTrainer, assistant-only loss<br/>paged_adamw_8bit"]
        B2["LoRA adapters<br/>r=16, alpha=32<br/>q/k/v/o + gate/up/down proj"] --> B3
        A5 --> B3
        B3 --> B4["outputs/qlora/<br/>adapter + train_log.jsonl"]
    end

    subgraph S3["3. Execution-Accuracy Evaluation"]
        C1["Base model<br/>generate_hf.py"] --> C4["sql_extract.py"]
        B4 --> C2["Fine-tuned model<br/>generate_hf.py + adapter"]
        C2 --> C4
        C3["GPT-4o-mini (optional)<br/>generate_openai.py"] --> C4
        C4 --> C5["eval_harness.py + sqlite_worker.py<br/>run predicted vs. gold SQL on SQLite"]
        C5 --> C6["score.py + compare.py + report.py<br/>results/*.json"]
    end

    subgraph S4["4. Merge & Serving"]
        B4 --> D1["merge_adapter.py<br/>standalone fp16 weights"]
        D1 --> D2["scripts/serve_vllm.sh<br/>vLLM server"]
        D2 --> D3["benchmark_api.py<br/>tokens/s & p50 latency"]
        D1 --> D4["model_card/README.md<br/>Hugging Face Hub"]
    end
```

## Project Structure

```text
text2sql-qlora/
├── configs/
│   └── qlora_qwen25_1_5b.yaml     # QLoRA hyperparameters
├── docs/
│   ├── ARCHITECTURE.md            # Pipeline and module breakdown
│   ├── TRAINING_AND_EVAL.md       # Data prep, Colab T4 training, eval guide
│   └── SERVING_AND_BENCHMARK.md   # Merging, vLLM serving, HF Hub upload
├── model_card/
│   └── README.md                  # Hugging Face model card
├── notebooks/
│   ├── colab_t4_qlora.ipynb       # Colab notebook (git clone workflow)
│   └── colab_run_from_zip.ipynb   # Colab notebook (zip upload workflow)
├── results/                       # Saved JSON outputs from runs and checks
├── scripts/
│   └── serve_vllm.sh              # Launch vLLM OpenAI-compatible server
├── src/text2sql/                  # Core package (prep, train, eval, merge, bench)
├── tests/                         # Unit tests (30 tests)
├── pyproject.toml
└── LICENSE
```

## Setup & Usage

### Local install & tests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

For GPU training dependencies (`torch`, `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`):

```bash
pip install -e ".[train]"
```

### Training on Google Colab (T4)

1. Open `notebooks/colab_t4_qlora.ipynb` (or `notebooks/colab_run_from_zip.ipynb`) in Google Colab and switch the runtime to **T4 GPU**.
2. Run all cells. The notebook downloads Spider, prepares `train.jsonl` and `dev.jsonl`, trains 1 epoch of QLoRA, and evaluates both the base model and the fine-tuned adapter on the same dev indices.
3. Set `EVAL_LIMIT = 0` in the notebook to score all 1,034 dev examples instead of the 100-question subset.

Note on T4 GPUs: `train_qlora.py` checks `torch.cuda.get_device_capability(0)[0] >= 8` and forces `torch.float16` (including `torch_dtype` on load) on T4/Turing GPUs so `trl`'s chunked logprob backward pass doesn't fail on unsupported `bfloat16` GEMMs.

### CLI workflow

```bash
# 1. Download and preprocess Spider
python -m text2sql.download_spider
python -m text2sql.prepare_data

# 2. Train QLoRA adapter (requires CUDA GPU)
python -m text2sql.train_qlora --config configs/qlora_qwen25_1_5b.yaml

# 3. Evaluate base vs. fine-tuned on the same dev subset
python -m text2sql.generate_hf --limit 100 --output results/base_dev.json
python -m text2sql.generate_hf --adapter outputs/qlora --indices-from results/base_dev.json --output results/finetuned_dev.json

# 4. Merge adapter and serve with vLLM
python -m text2sql.merge_adapter --adapter outputs/qlora --output outputs/merged
bash scripts/serve_vllm.sh outputs/merged
python -m text2sql.benchmark_api --output results/benchmark.json

# 5. Rebuild markdown summary table from results/
python -m text2sql.report --results-dir results
```

## How Evaluation Works

`eval_harness.py` extracts the first `SELECT` or `WITH` statement from the model output and runs both the predicted query and the gold query read-only against the corresponding Spider SQLite database in an isolated worker process with timeouts. Result rows are compared as multisets (order only matters when the outer gold query has `ORDER BY`), and numeric values compare up to 6 decimal places. Errors, timeouts, and empty outputs count as wrong.

Normalized exact match is reported alongside execution accuracy as a secondary string check (comments stripped, whitespace collapsed, lowercased). It is not the official Spider exact-set-match metric, and this harness uses the original Spider dev SQLite files rather than Spider test-suite accuracy.

## Docs

- [Architecture](docs/ARCHITECTURE.md)
- [Training & Evaluation](docs/TRAINING_AND_EVAL.md)
- [Serving & Benchmarking](docs/SERVING_AND_BENCHMARK.md)
- [Model Card](model_card/README.md)

## License

Code is under the [MIT License](LICENSE). Spider is CC BY-SA 4.0 (downloaded separately, not included in this repo) and `Qwen2.5-1.5B-Instruct` is Apache 2.0.
