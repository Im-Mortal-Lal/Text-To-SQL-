"""Execution-based Spider evaluation.

The harness builds the same chat prompt as training, takes a completion from
one backend, executes the predicted SQL and the gold SQL on the Spider
SQLite file, and compares result tables. Backends:

- ``gold`` returns the gold SQL. This is a harness self-check, not a model.
- ``constant`` returns one fixed string, used to show the metric can fail.
- ``hf`` runs a local Hugging Face model, optionally with a LoRA adapter.
- ``openai`` calls an OpenAI-compatible chat API. The hosted GPT baseline
  is used only when ``OPENAI_API_KEY`` is set. A local vLLM server is used
  when ``--base-url`` points at it.

Every summary JSON records the command, hardware, UTC time, subset size,
and the example indices. A run that cannot start because a key or GPU is
missing writes ``"measured": false`` and does not invent a score.
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
import sys
from pathlib import Path

from text2sql import PROMPT_VERSION
from text2sql.execute import SqliteExecutor
from text2sql.hardness import eval_hardness
from text2sql.hardware import describe_hardware, utc_now
from text2sql.prompts import build_messages
from text2sql.schema import render_schema
from text2sql.score import score_prediction, summarize
from text2sql.spider import db_path, load_examples


def _indices(n: int, limit: int, seed: int, indices_from: Path | None) -> list[int]:
    if indices_from is not None:
        payload = json.loads(indices_from.read_text(encoding="utf-8"))
        indices = payload["indices"] if isinstance(payload, dict) else payload
        if any(not isinstance(i, int) or i < 0 or i >= n for i in indices):
            raise SystemExit(f"Indices in {indices_from} are outside 0..{n - 1}")
        return list(indices)
    if limit <= 0 or limit >= n:
        return list(range(n))
    return sorted(random.Random(seed).sample(range(n), limit))


def _write_unmeasured(path: Path, reason: str, extra: dict | None = None) -> None:
    payload = {
        "measured": False,
        "reason": reason,
        "date_utc": utc_now(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "hardware": describe_hardware(),
        "prompt_version": PROMPT_VERSION,
    }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(reason)


def _load_generator(args: argparse.Namespace):
    if args.backend == "hf":
        from text2sql.generate_hf import HFGenerator

        return HFGenerator(
            model_name=args.model,
            adapter_path=args.adapter,
            load_in_4bit=args.load_in_4bit,
            max_new_tokens=args.max_new_tokens,
        )
    if args.backend == "openai":
        from text2sql.generate_openai import OpenAIGenerator, openai_available

        ok, detail = openai_available(args.base_url)
        if not ok:
            return detail
        return OpenAIGenerator(
            model=args.model,
            base_url=args.base_url,
            max_tokens=args.max_new_tokens,
        )
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate text-to-SQL by executing Spider SQL.")
    parser.add_argument("--spider-dir", type=Path, default=Path("data/spider"))
    parser.add_argument("--split", default="dev", choices=["train", "train_others", "dev", "test"])
    parser.add_argument("--backend", required=True, choices=["gold", "constant", "hf", "openai"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory for --backend hf.")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL. Defaults to the OpenAI API.")
    parser.add_argument("--constant-sql", default="SELECT 1")
    parser.add_argument("--limit", type=int, default=0, help="Eval subset size. 0 means the full split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--indices-from", type=Path, default=None, help="Reuse indices from an earlier summary JSON.")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args(argv)

    if args.backend == "openai":
        from text2sql.generate_openai import openai_available

        ok, detail = openai_available(args.base_url)
        if not ok:
            _write_unmeasured(
                args.output,
                detail,
                extra={
                    "what": "hosted baseline",
                    "backend": "openai",
                    "model": args.model,
                    "metric": "execution_accuracy",
                    "execution_accuracy": None,
                },
            )
            raise SystemExit(2)

    examples = load_examples(args.spider_dir, args.split)
    indices = _indices(len(examples), args.limit, args.seed, args.indices_from)
    generator = _load_generator(args)
    if isinstance(generator, str):
        _write_unmeasured(args.output, generator, extra={"backend": args.backend, "model": args.model})
        raise SystemExit(2)

    schemas: dict[str, str] = {}
    scored: list[dict] = []
    predictions_path = args.output.with_suffix(args.output.suffix + ".predictions.jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with SqliteExecutor(timeout_s=args.timeout) as executor, predictions_path.open("w", encoding="utf-8") as pred_file:
        for done, index in enumerate(indices, start=1):
            example = examples[index]
            db_id = example["db_id"]
            path = db_path(args.spider_dir, db_id, args.split)
            if db_id not in schemas:
                schemas[db_id] = render_schema(path) if path.is_file() else ""
            messages = build_messages(
                schemas[db_id],
                example["question"],
                sql=None,
                db_id=db_id,
            )
            if args.backend == "gold":
                predicted = example["query"]
            elif args.backend == "constant":
                predicted = args.constant_sql
            else:
                predicted = generator.generate(messages)
            row = score_prediction(example["query"], predicted, path, executor)
            row.update(
                {
                    "index": index,
                    "id": f"{args.split}-{index}",
                    "db_id": db_id,
                    "hardness": eval_hardness(example.get("sql")),
                    "question": example["question"],
                    "gold_sql": example["query"],
                    "pred_text": predicted,
                }
            )
            scored.append(row)
            pred_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            if args.progress_every and done % args.progress_every == 0:
                correct = sum(1 for item in scored if item["execution_match"])
                print(f"{done}/{len(indices)} execution_correct={correct}", file=sys.stderr)

    summary = summarize(scored)
    is_self_check = args.backend in {"gold", "constant"}
    payload = {
        "measured": True,
        "metric": "execution_accuracy",
        "self_check": is_self_check,
        "note": (
            "Harness self-check. The backend is not a language model, so these "
            "numbers are not model accuracy and are not resume metrics."
            if is_self_check
            else "Model execution accuracy on the recorded Spider subset."
        ),
        "date_utc": utc_now(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "hardware": describe_hardware(),
        "prompt_version": PROMPT_VERSION,
        "split": args.split,
        "split_size": len(examples),
        "subset_size": len(indices),
        "seed": args.seed,
        "indices": indices,
        "backend": args.backend,
        "model": None if is_self_check else args.model,
        "adapter": args.adapter,
        "load_in_4bit": args.load_in_4bit,
        "base_url": args.base_url,
        "timeout_s": args.timeout,
        "max_new_tokens": args.max_new_tokens,
        "predictions": str(predictions_path),
        **summary,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    accuracy = payload["execution_accuracy"]
    exact = payload["normalized_exact_match"]
    print(
        f"subset={payload['subset_size']} "
        f"execution_accuracy={accuracy:.4f} "
        f"normalized_exact_match={exact:.4f} "
        f"gold_errors={payload['n_gold_error']}"
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
