"""Merge a LoRA adapter into the base model and save a standalone checkpoint.

vLLM serves a merged model. The adapter from QLoRA training stays 4-bit only
during training; the merge loads the base model in float16 and folds the
adapter weights in. This needs roughly 3 GB of RAM for the 1.5B model and
does not publish anything.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into the base model.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.adapter.is_dir():
        raise SystemExit(f"Adapter directory does not exist: {args.adapter}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.float16,
        device_map="cpu",
    )
    peft_model = PeftModel.from_pretrained(base, str(args.adapter))
    merged = peft_model.merge_and_unload()
    args.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.save_pretrained(args.out)
    print(f"Merged model written to {args.out.resolve()}")
    print("Nothing was uploaded. See model_card/README.md before any Hub publish.")


if __name__ == "__main__":
    main(sys.argv[1:])
