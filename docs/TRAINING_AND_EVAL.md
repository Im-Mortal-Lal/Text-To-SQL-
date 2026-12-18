# Training and Evaluation Guide

Step-by-step instructions to reproduce data preparation, QLoRA training on a Colab T4 GPU, and execution-accuracy evaluation.

## 1. Environment

| Step | Hardware | Extras |
| --- | --- | --- |
| Install, tests, Spider download, data prep, harness self-checks | CPU | `pip install -e ".[dev]"`, `pip install gdown` |
| QLoRA training, base vs. fine-tuned evaluation | CUDA GPU (Colab T4, 16 GB) | `pip install -e ".[train]"` |
| GPT-4o-mini baseline | any, network | `pip install -e ".[openai]"` and `OPENAI_API_KEY` |

Python 3.10 or newer. The train extra does not depend on `torch`, so it keeps the CUDA build of PyTorch that Colab already has. Versions pinned in `pyproject.toml`: `transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install gdown
python -m pytest          # 30 tests
```

## 2. Data preparation

```bash
python -m text2sql.download_spider --dest data/spider
python -m text2sql.prepare_data --spider-dir data/spider --out-dir data/processed \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct --stats-out results/data_prep.json
python -m text2sql.check_hardness --spider-dir data/spider --output results/hardness_check.json
```

Expected from the committed `results/data_prep.json`:
- 7,000 training examples from 140 databases, 1,034 dev examples from 20 databases, no missing databases.
- Train token lengths p50 408, p99 2,215, max 2,352; 82 sequences over 2,048 tokens and 0 over 4,096.

Optional: pass the official Spider `evaluation.py` to `check_hardness.py --official` to verify hardness labels.

## 3. Harness self-check (CPU)

```bash
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend gold \
  --output results/harness_self_check_gold.json
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend constant \
  --constant-sql "SELECT 1" --output results/harness_self_check_constant.json
```

Committed results on all 1,034 dev questions: gold SQL 100.00% execution / 100.00% exact; constant `SELECT 1` 1.06% execution / 0.00% exact.

## 4. Training on a Colab T4

### Option A: notebook from GitHub

1. Push this repository to GitHub.
2. In Colab, upload `notebooks/colab_t4_qlora.ipynb` and set **Runtime → Change runtime type → T4 GPU**.
3. Set `REPO_URL` to your GitHub repository URL in the setup cell.
4. **Runtime → Run all**.

### Option B: command line in any GPU runtime

```bash
pip install -e ".[train]" gdown
python -m text2sql.download_spider --dest data/spider
python -m text2sql.prepare_data --spider-dir data/spider --out-dir data/processed \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct --stats-out results/data_prep.json
python -m text2sql.train_qlora --config configs/qlora_qwen25_1_5b.yaml --wandb auto
```

`notebooks/colab_run_from_zip.ipynb` runs the same pipeline from an uploaded project zip instead of a git clone; its evaluation default is the full dev set (`EVAL_LIMIT = 0`).

### Hyperparameters (`configs/qlora_qwen25_1_5b.yaml`)

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Quantization | 4-bit NF4, double quantization |
| LoRA | r 16, alpha 32, dropout 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Epochs | 1 |
| Batch size / gradient accumulation | 1 / 16 (effective 16) |
| Learning rate / schedule | 2e-4 / cosine, warmup ratio 0.03 |
| Optimizer | `paged_adamw_8bit` |
| Max sequence length | 4,096 |
| Loss | assistant-only, no packing |
| Gradient checkpointing | on |
| Seed | 42 |
| Planned steps (dry run, 7,000 examples) | 438 optimizer steps, 13 warmup steps |

### The T4 float16 fix

The first T4 attempt failed at the first training step:

```
RuntimeError: gemm input type at::BFloat16 and output type float is only supported
for CUDA devices with compute capability 8.0 or higher
```

Cause: the T4 has compute capability 7.5 and no native bfloat16, but `torch.cuda.is_bf16_supported()` returned true because recent PyTorch versions count emulated bfloat16. The model was therefore trained in bfloat16, and TRL's chunked log-probability kernel failed in the backward pass.

Fix, already applied in `src/text2sql/train_qlora.py`:

```python
# before
compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
# after
compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
```

and the model load now passes the dtype explicitly:

```python
model = AutoModelForCausalLM.from_pretrained(
    config["model_name"],
    quantization_config=quant,
    torch_dtype=compute_dtype,
    device_map="auto",
)
```

After this change the T4 run completed training and evaluation. On GPUs with compute capability 8.0 or higher (A100, L4, and newer) the script still uses bfloat16.

### Training outputs

| File | Content |
| --- | --- |
| `outputs/qlora/adapter_config.json`, `adapter_model.safetensors` | trained LoRA adapter |
| `outputs/qlora/train_log.jsonl` | loss and learning rate per logging step (every 10 steps) |
| `outputs/qlora/train_summary.json` | resolved config, compute dtype, train example count, final training metrics |
| `outputs/qlora/run_config.json` | resolved config written before training |

### Optional Weights & Biases

Set `WANDB_API_KEY` (and optionally `WANDB_PROJECT`) before training for online logging. `--wandb offline` logs locally for a later `wandb sync`; `--wandb off` disables it. Without a key, loss is logged only to `outputs/qlora/train_log.jsonl`.

## 5. Evaluation

```bash
# Base model: 100 seeded dev questions (use --limit 0 for all 1,034)
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend hf \
  --model Qwen/Qwen2.5-1.5B-Instruct --load-in-4bit --limit 100 --seed 42 \
  --output results/base_dev.json

# Fine-tuned model: exactly the same questions
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend hf \
  --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/qlora --load-in-4bit \
  --indices-from results/base_dev.json --output results/finetuned_dev.json

# Optional GPT-4o-mini baseline on the same questions (needs OPENAI_API_KEY)
python -m text2sql.eval_harness --spider-dir data/spider --split dev --backend openai \
  --model gpt-4o-mini --indices-from results/base_dev.json \
  --output results/hosted_baseline.json
```

**Full dev evaluation.** In the Colab notebook set `EVAL_LIMIT = 0`; on the command line omit `--limit` or pass `--limit 0`. Check `subset_size` in the JSON: it is 1,034 for a full run. The full run generates one question at a time, so it takes much longer than 100 questions. Report a full-dev score separately from the 100-question score.

### Measured results (Colab T4, 2026-12-18)

| Model | Execution accuracy | Normalized exact match | Subset |
| --- | --- | --- | --- |
| Base `Qwen/Qwen2.5-1.5B-Instruct` | 44.00% | 5.00% | 100 of 1,034 dev |
| QLoRA fine-tuned, 1 epoch | 63.00% | 38.00% | same 100 of 1,034 dev |
| Change | +19.00 pp | +33.00 pp | |

Not yet measured: full 1,034-question dev evaluation, GPT-4o-mini baseline.

## 6. Reading and regenerating results

```bash
python -m text2sql.report --results-dir results
```

Each evaluation JSON contains:
- `measured`, `self_check`, `date_utc`, `command`, `hardware`, `prompt_version`
- `split_size`, `subset_size`, `seed`, `indices`
- `backend`, `model`, `adapter`, `load_in_4bit`
- `execution_accuracy`, `normalized_exact_match`, and their correct counts
- `by_hardness` with per-bucket accuracy
- `n_gold_error`, `n_pred_error`, `n_timeout`, `n_no_sql`, `n_truncated`

Per-example predictions are in `<output>.json.predictions.jsonl`, which is git-ignored.

To inspect a run quickly:

```bash
python -c "import json; d=json.load(open('results/finetuned_dev.json')); print(d['subset_size'], d['execution_accuracy'], d['normalized_exact_match']); print(json.dumps(d['by_hardness'], indent=2))"
```

## 7. Save your artifacts

Colab runtimes are wiped when they disconnect. Before that happens, download `results/`, `outputs/qlora/`, and `outputs/merged/` if you created it. `colab_run_from_zip.ipynb` has a final cell that packs these into `text2sql_results.zip`. Commit the model-eval JSON files (`results/base_dev.json`, `results/finetuned_dev.json`) so the repository's results table can be regenerated; keep adapter weights for the Hugging Face Hub rather than git.
