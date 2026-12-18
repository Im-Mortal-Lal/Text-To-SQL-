"""QLoRA supervised fine-tuning for Qwen2.5-1.5B-Instruct.

The training recipe is 4-bit NF4 quantization (bitsandbytes) plus a LoRA
adapter on every attention and MLP projection. TRL's ``SFTTrainer`` trains
on the chat ``messages`` column and, by default, masks the loss to the
assistant turn. Weights & Biases is used only when a key is present or
``--wandb offline`` is set. Otherwise loss is written to a local JSONL file.

This script does not start training unless a CUDA GPU is visible. There is
no CPU fallback that pretends to be the fine-tune.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path

from text2sql import PROMPT_VERSION
from text2sql.hardware import describe_hardware, utc_now

DEFAULTS = {
    "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
    "train_jsonl": "data/processed/train.jsonl",
    "output_dir": "outputs/qlora",
    "num_train_epochs": 1,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 16,
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.03,
    "weight_decay": 0.0,
    "max_seq_length": 4096,
    "logging_steps": 10,
    "save_strategy": "epoch",
    "seed": 42,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "assistant_only_loss": True,
    "packing": False,
    "optim": "paged_adamw_8bit",
    "gradient_checkpointing": True,
}


def _load_config(path: Path | None) -> dict:
    config = dict(DEFAULTS)
    if path is None:
        return config
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        loaded = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise SystemExit("PyYAML is required to read a YAML config. Use a .json config instead.") from exc
        loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict):
        raise SystemExit(f"{path} must be a mapping")
    config.update(loaded)
    return config


def _count_jsonl(path: Path) -> int | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _warmup_steps(n_examples: int, config: dict) -> int:
    """Turn warmup_ratio into a step count. This transformers build has warmup_steps only."""
    if config.get("warmup_steps"):
        return int(config["warmup_steps"])
    per_step = int(config["per_device_train_batch_size"]) * int(config["gradient_accumulation_steps"])
    steps_per_epoch = math.ceil(n_examples / per_step)
    total_steps = math.ceil(steps_per_epoch * float(config["num_train_epochs"]))
    return max(1, int(round(float(config["warmup_ratio"]) * total_steps)))


def _resolve_wandb(choice: str) -> str:
    choice = choice.lower()
    key = os.environ.get("WANDB_API_KEY")
    mode = os.environ.get("WANDB_MODE", "")
    if choice == "off":
        return "none"
    if choice == "offline":
        os.environ["WANDB_MODE"] = "offline"
        return "wandb"
    if choice == "online":
        if not key:
            raise SystemExit("WANDB_API_KEY is not set, so online W&B logging was not started.")
        return "wandb"
    if key or mode in {"offline", "dryrun"}:
        return "wandb"
    return "none"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="QLoRA SFT for Spider text-to-SQL.")
    parser.add_argument("--config", type=Path, default=Path("configs/qlora_qwen25_1_5b.yaml"))
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--wandb", choices=["auto", "online", "offline", "off"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Write the resolved config and exit. Does not train.")
    args = parser.parse_args(argv)

    config = _load_config(args.config if args.config.is_file() else None)
    if args.train_jsonl is not None:
        config["train_jsonl"] = str(args.train_jsonl)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    if args.epochs is not None:
        config["num_train_epochs"] = args.epochs
    report_to = _resolve_wandb(args.wandb)
    config["report_to"] = report_to
    config["wandb_mode_requested"] = args.wandb
    config["prompt_version"] = PROMPT_VERSION
    n_examples = _count_jsonl(Path(config["train_jsonl"]))
    if n_examples:
        config["planned_optimizer_steps"] = math.ceil(
            math.ceil(
                n_examples
                / (int(config["per_device_train_batch_size"]) * int(config["gradient_accumulation_steps"]))
            )
            * float(config["num_train_epochs"])
        )
        config["planned_warmup_steps"] = _warmup_steps(n_examples, config)
    else:
        config["planned_warmup_steps"] = "not computed; training JSONL was not on disk"

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "measured": False,
        "what": "resolved QLoRA hyperparameters",
        "training_ran": False,
        "loss": "not measured",
        "date_utc": utc_now(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "hardware": describe_hardware(),
        "config": config,
    }
    (output_dir / "run_config.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        resolved["reason"] = "Dry run only. Training was not started, so loss is not measured."
        summary_path = Path("results/train_dry_run.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(resolved, indent=2))
        print("Dry run only. Training did not start and no loss was measured.")
        print(f"Wrote {summary_path}")
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU is visible. QLoRA training did not start. "
            "Run the Colab notebook on a T4. Loss remains not measured."
        )
    if not config["load_in_4bit"]:
        raise SystemExit("This script is the 4-bit QLoRA path. Set load_in_4bit true.")

    train_path = Path(config["train_jsonl"])
    if not train_path.is_file():
        raise SystemExit(f"Missing training JSONL: {train_path}. Run python -m text2sql.prepare_data first.")
    messages = []
    with train_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                messages.append({"messages": json.loads(line)["messages"]})
    dataset = Dataset.from_list(messages)
    warmup_steps = _warmup_steps(len(messages), config)
    config["planned_warmup_steps"] = warmup_steps

    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(config["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        quantization_config=quant,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=bool(config["gradient_checkpointing"]),
    )
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora = LoraConfig(
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(config["target_modules"]),
    )
    log_path = output_dir / "train_log.jsonl"

    class JsonlLogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
            if not logs:
                return
            record = {"step": state.global_step}
            for key, value in logs.items():
                if isinstance(value, (int, float)):
                    record[key] = value
                else:
                    record[key] = str(value)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    use_bf16 = compute_dtype == torch.bfloat16
    sft_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=float(config["num_train_epochs"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        learning_rate=float(config["learning_rate"]),
        lr_scheduler_type=config["lr_scheduler_type"],
        warmup_steps=warmup_steps,
        weight_decay=float(config["weight_decay"]),
        logging_steps=int(config["logging_steps"]),
        save_strategy=config["save_strategy"],
        bf16=use_bf16,
        fp16=not use_bf16,
        activation_checkpointing=bool(config["gradient_checkpointing"]),
        max_length=int(config["max_seq_length"]),
        packing=bool(config["packing"]),
        assistant_only_loss=bool(config["assistant_only_loss"]),
        report_to=report_to,
        optim=config["optim"],
        seed=int(config["seed"]),
        remove_unused_columns=False,
        dataset_num_proc=1,
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora,
        callbacks=[JsonlLogCallback()],
    )
    train_result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    metrics = {key: float(value) for key, value in train_result.metrics.items() if isinstance(value, (int, float))}
    summary = {
        "measured": True,
        "what": "QLoRA training metrics",
        "training_ran": True,
        "date_utc": utc_now(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "hardware": describe_hardware(),
        "prompt_version": PROMPT_VERSION,
        "config": config,
        "compute_dtype": str(compute_dtype).replace("torch.", ""),
        "train_examples": len(messages),
        "metrics": metrics,
        "log_history_path": str(log_path),
        "adapter_dir": str(output_dir),
    }
    summary_path = output_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
