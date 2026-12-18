"""Generate a handful of SQL strings with the base model on CPU.

This is a smoke test of the prompt and the tokenizer. It is not Spider dev
accuracy, and it is not a QLoRA result. A CUDA machine should use
``eval_harness`` instead. If the weights cannot be loaded, the JSON records
the failure and leaves the score unmeasured.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import traceback
from pathlib import Path

from text2sql import PROMPT_VERSION
from text2sql.execute import SqliteExecutor
from text2sql.hardware import describe_hardware, utc_now
from text2sql.prompts import build_messages
from text2sql.schema import render_schema
from text2sql.score import score_prediction
from text2sql.spider import db_path, load_examples


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CPU smoke test of base-model generation.")
    parser.add_argument("--spider-dir", type=Path, default=Path("data/spider"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("results/cpu_inference_smoke.json"))
    args = parser.parse_args(argv)

    base = {
        "smoke_test": True,
        "not_resume_metric": True,
        "what": "CPU inference smoke test",
        "note": (
            "A few greedy generations on CPU to show the prompt runs. "
            "Not Spider dev accuracy and not a fine-tuned model."
        ),
        "date_utc": utc_now(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "hardware": describe_hardware(),
        "prompt_version": PROMPT_VERSION,
        "model": args.model,
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torch

        if torch.cuda.is_available():
            base.update(
                {
                    "measured": False,
                    "reason": "A CUDA GPU is visible. Use eval_harness for model scores. This CPU smoke test was not run.",
                }
            )
            args.output.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
            print(base["reason"])
            return

        from text2sql.generate_hf import HFGenerator

        generator = HFGenerator(
            model_name=args.model,
            adapter_path=None,
            load_in_4bit=False,
            max_new_tokens=args.max_new_tokens,
            cpu_dtype="bfloat16",
        )
        examples = load_examples(args.spider_dir, "dev")[: args.limit]
        rows = []
        with SqliteExecutor(timeout_s=5.0) as executor:
            for index, example in enumerate(examples):
                path = db_path(args.spider_dir, example["db_id"], "dev")
                schema = render_schema(path)
                messages = build_messages(schema, example["question"], db_id=example["db_id"])
                predicted = generator.generate(messages)
                scored = score_prediction(example["query"], predicted, path, executor)
                rows.append(
                    {
                        "index": index,
                        "db_id": example["db_id"],
                        "question": example["question"],
                        "gold_sql": example["query"],
                        "pred_text": predicted,
                        "pred_sql": scored["pred_sql"],
                        "execution_match": scored["execution_match"],
                        "exact_match": scored["exact_match"],
                    }
                )
        base.update(
            {
                "measured": True,
                "n": len(rows),
                "generations": rows,
                "execution_matches_in_smoke_sample": sum(1 for row in rows if row["execution_match"]),
            }
        )
    except Exception as exc:  # noqa: BLE001 - the smoke test must record the failure
        base.update(
            {
                "measured": False,
                "reason": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        args.output.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
        print(base["reason"])
        raise SystemExit(1)
    args.output.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"measured": True, "n": base["n"]}, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
