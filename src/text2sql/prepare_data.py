"""Build chat-format JSONL for Spider train and dev.

Each line has the question, the gold SQL, the rendered schema, the Spider
hardness label, and the chat ``messages`` used for training. Dev lines omit
the assistant turn so the file can be fed to generation without leaking the
answer into the prompt. Pass ``--include-train-others`` to add the extra
1,659 ``train_others.json`` examples on top of the 7,000-example
``train_spider.json`` split. The default matches the training split named
in the project plan.

Token lengths are measured only when ``--tokenizer`` is set and
``transformers`` can load that tokenizer. They are not estimated.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import Counter
from pathlib import Path

from text2sql import PROMPT_VERSION
from text2sql.hardness import eval_hardness
from text2sql.hardware import describe_hardware, utc_now
from text2sql.prompts import build_messages
from text2sql.schema import render_schema
from text2sql.spider import db_path, load_examples


def _percentile(sorted_values: list[int], fraction: float) -> int | None:
    if not sorted_values:
        return None
    index = min(len(sorted_values) - 1, max(0, int(round(fraction * (len(sorted_values) - 1)))))
    return sorted_values[index]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_rows(spider_dir: Path, split: str, *, include_gold: bool) -> tuple[list[dict], dict]:
    examples = load_examples(spider_dir, split)
    schemas: dict[str, str] = {}
    rows: list[dict] = []
    missing_db = 0
    empty_schema = 0
    for index, example in enumerate(examples):
        db_id = example["db_id"]
        path = db_path(spider_dir, db_id, split)
        if db_id not in schemas:
            if not path.is_file():
                schemas[db_id] = ""
            else:
                schemas[db_id] = render_schema(path)
        schema = schemas[db_id]
        if not path.is_file():
            missing_db += 1
        if not schema:
            empty_schema += 1
        gold = example["query"]
        messages = build_messages(
            schema,
            example["question"],
            sql=gold if include_gold else None,
            db_id=db_id,
        )
        rows.append(
            {
                "id": f"{split}-{index}",
                "split": split,
                "db_id": db_id,
                "question": example["question"],
                "sql": gold,
                "schema": schema,
                "hardness": eval_hardness(example.get("sql")),
                "db_path": str(path),
                "messages": messages,
                "prompt_version": PROMPT_VERSION,
            }
        )
    stats = {
        "split": split,
        "n_examples": len(rows),
        "n_databases": len({row["db_id"] for row in rows}),
        "n_missing_db": missing_db,
        "n_empty_schema": empty_schema,
        "hardness": dict(Counter(row["hardness"] for row in rows)),
    }
    return rows, stats


def measure_token_lengths(rows: list[dict], tokenizer_name: str) -> dict:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is not installed, so token lengths were not measured. "
            "Install the train extra or omit --tokenizer."
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    lengths = []
    for row in rows:
        encoded = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
        )
        # Transformers 5 returns a mapping with input_ids. len() of that mapping
        # is the number of fields, not the number of tokens.
        if hasattr(encoded, "keys") and "input_ids" in encoded:
            input_ids = encoded["input_ids"]
        else:
            input_ids = encoded
        if input_ids and isinstance(input_ids[0], (list, tuple)):
            input_ids = input_ids[0]
        lengths.append(len(input_ids))
    ordered = sorted(lengths)
    return {
        "tokenizer": tokenizer_name,
        "n": len(ordered),
        "min": ordered[0] if ordered else None,
        "p50": _percentile(ordered, 0.50),
        "p90": _percentile(ordered, 0.90),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
        "max": ordered[-1] if ordered else None,
        "n_over_2048": sum(1 for value in ordered if value > 2048),
        "n_over_4096": sum(1 for value in ordered if value > 4096),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare Spider chat JSONL.")
    parser.add_argument("--spider-dir", type=Path, default=Path("data/spider"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--include-train-others", action="store_true")
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Optional model id. When set, record real chat-template token lengths.",
    )
    parser.add_argument("--stats-out", type=Path, default=Path("results/data_prep.json"))
    args = parser.parse_args(argv)

    train_rows, train_stats = build_rows(args.spider_dir, "train", include_gold=True)
    if args.include_train_others:
        extra_rows, extra_stats = build_rows(args.spider_dir, "train_others", include_gold=True)
        for index, row in enumerate(extra_rows):
            row["id"] = f"train-others-{index}"
        train_rows.extend(extra_rows)
    else:
        extra_stats = None
    dev_rows, dev_stats = build_rows(args.spider_dir, "dev", include_gold=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.jsonl"
    dev_path = args.out_dir / "dev.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(dev_path, dev_rows)

    token_report = None
    if args.tokenizer:
        token_report = {
            "train": measure_token_lengths(train_rows, args.tokenizer),
            "dev_prompt_only": measure_token_lengths(dev_rows, args.tokenizer),
        }

    report = {
        "measured": True,
        "what": "spider chat-format data preparation counts",
        "not_model_accuracy": True,
        "date_utc": utc_now(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "hardware": describe_hardware(),
        "prompt_version": PROMPT_VERSION,
        "include_train_others": args.include_train_others,
        "train_spider": train_stats,
        "train_others": extra_stats,
        "train_examples_written": len(train_rows),
        "dev": dev_stats,
        "paths": {"train": str(train_path), "dev": str(dev_path)},
        "token_lengths": token_report if token_report is not None else "not measured",
    }
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("train_examples_written", "dev", "token_lengths")}, indent=2))
    print(f"Wrote {train_path} ({len(train_rows)} lines) and {dev_path} ({len(dev_rows)} lines)")
    print(f"Wrote {args.stats_out}")


if __name__ == "__main__":
    main(sys.argv[1:])
