# Reproduce the CPU checks from a fresh clone. GPU targets call the same
# commands the Colab notebook runs; they exit without a score when no GPU is visible.

PYTHON ?= python3
SPIDER_DIR ?= data/spider

.PHONY: test prepare hardness train-dry-run gpu-check self-check report train eval-base

test:
	$(PYTHON) -m pytest

prepare:
	$(PYTHON) -m text2sql.prepare_data --spider-dir $(SPIDER_DIR) --out-dir data/processed --stats-out results/data_prep.json

hardness:
	$(PYTHON) -m text2sql.check_hardness --spider-dir $(SPIDER_DIR) --output results/hardness_check.json

train-dry-run:
	$(PYTHON) -m text2sql.train_qlora --dry-run --config configs/qlora_qwen25_1_5b.yaml

gpu-check:
	$(PYTHON) -m text2sql.gpu_check --output results/gpu_check.json

self-check:
	$(PYTHON) -m text2sql.eval_harness --spider-dir $(SPIDER_DIR) --split dev --backend gold --output results/harness_self_check_gold.json
	$(PYTHON) -m text2sql.eval_harness --spider-dir $(SPIDER_DIR) --split dev --backend constant --constant-sql "SELECT 1" --output results/harness_self_check_constant.json

report:
	$(PYTHON) -m text2sql.report --results-dir results

train:
	$(PYTHON) -m text2sql.train_qlora --config configs/qlora_qwen25_1_5b.yaml

eval-base:
	$(PYTHON) -m text2sql.eval_harness --spider-dir $(SPIDER_DIR) --split dev --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --load-in-4bit --output results/base_dev.json
