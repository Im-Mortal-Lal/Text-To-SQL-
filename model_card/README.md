---
language:
  - en
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
  - text-to-sql
  - qlora
  - spider
  - peft
datasets:
  - spider
pipeline_tag: text-generation
---

# Qwen2.5-1.5B-Instruct Spider text-to-SQL (QLoRA)

LoRA adapter trained on top of [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) with 4-bit QLoRA to translate a natural-language question plus a SQLite schema into one SQLite query, using the [Spider](https://yale-lily.github.io/spider) dataset. Trained by Koturu Lalit Mohan as a portfolio project.

Nothing has been uploaded to the Hub from this repository yet. Before publishing, add any newly measured results from their JSON files and remove the matching "Not yet measured" lines. Do not fill in numbers from anywhere else.

## Model description

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0)
- **Method:** QLoRA, 4-bit NF4 with double quantization, LoRA adapters on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Task:** text-to-SQL for SQLite
- **Prompt (`spider-schema-v1`):** system instruction to return only SQL; user turn with the database id, the database's `CREATE TABLE` statements (including primary and foreign keys), and the question; the model generates the query.

## Training data

- Spider 1.0 `train_spider.json`: 7,000 examples from 140 databases (`results/data_prep.json`).
- The assistant target is the gold SQL only; loss is computed on the assistant turn.
- Spider is licensed CC BY-SA 4.0 (Yu et al., EMNLP 2018).

## Training procedure

Configured in `configs/qlora_qwen25_1_5b.yaml`:

| Item | Value |
| --- | --- |
| Hardware | Google Colab T4 GPU (training and evaluation run on 2026-12-18) |
| Epochs | 1 |
| Learning rate | 2e-4, cosine schedule, warmup ratio 0.03 |
| Batch size | 1, gradient accumulation 16 (effective 16) |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Max sequence length | 4,096 |
| Optimizer | `paged_adamw_8bit` |
| Compute dtype | float16 on the T4 (compute capability 7.5) |
| Train loss | not reported here (see `outputs/qlora/train_summary.json` from the training run) |

## Evaluation

Execution accuracy: the predicted SQL and the gold SQL are executed read-only on the example's Spider dev SQLite database, and the result tables are compared as multisets. Row order matters only when the outer gold query has `ORDER BY`. Normalized exact match is a separate whitespace-and-case-insensitive string check.

Measured on a Colab T4 on 2026-12-18, on the same seeded 100 questions from the 1,034-question Spider dev set:

| System | Execution accuracy | Normalized exact match | Subset |
| --- | --- | --- | --- |
| Base Qwen2.5-1.5B-Instruct | 44.00% | 5.00% | 100 of 1,034 dev |
| This fine-tune (1 epoch QLoRA) | 63.00% | 38.00% | same 100 of 1,034 dev |
| Change | +19.00 pp | +33.00 pp | |
| GPT-4o-mini hosted baseline | Not yet measured | Not yet measured | |

The full 1,034-question Spider dev evaluation is **Not yet measured**. The 100-question scores should not be presented as full dev scores.

Harness self-checks on all 1,034 dev questions: gold SQL as the prediction scores 100.00% execution accuracy; a constant `SELECT 1` scores 1.06%.

## Serving

| Metric | Value |
| --- | --- |
| vLLM output tokens/s | Not yet measured |
| vLLM p50 latency | Not yet measured |

## How to use

Build the prompt with `text2sql.prompts.build_messages(schema, question, db_id=db_id)` and generate greedily, or load the adapter directly:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_id = "<your-username>/<adapter-repo>"

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter_id)
model.eval()
```

Decode only the new tokens and take the first `SELECT` or `WITH` statement. Run generated SQL only against databases you can afford to treat as untrusted; the project harness opens Spider files read-only.

## Limitations

- Scores above come from a 100-question subset, not the full dev set or the hidden Spider test set.
- Execution accuracy on the original Spider dev databases is not Spider test-suite accuracy, which reruns queries on perturbed databases. The normalized exact match here is not the official Spider exact-set-match metric.
- A 1.5B model can fail on nested queries, uncommon joins, and values that must be copied exactly from the question.
- Trained and evaluated on SQLite; other SQL dialects may need different syntax.

## Citation

Spider: Yu et al., "Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task", EMNLP 2018. Qwen2.5: Qwen team.
