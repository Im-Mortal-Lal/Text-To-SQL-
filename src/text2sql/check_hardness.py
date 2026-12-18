"""Count Spider hardness labels, and optionally compare them to the public evaluator.

Pass ``--official`` a copy of ``evaluation.py`` from https://github.com/taoyds/spider
to check that this package's labels match that script. The file is not vendored.
Without it, the command only reports this package's counts.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import Counter
from pathlib import Path

from text2sql.hardness import eval_hardness
from text2sql.hardware import describe_hardware, utc_now
from text2sql.spider import load_examples


def _official_hardness(path: Path):
    source = path.read_text(encoding="utf-8")
    source = source.replace(
        "from process_sql import tokenize, get_schema, get_tables_with_alias, Schema, get_sql",
        "pass",
    )
    namespace: dict = {}
    exec(compile(source, str(path), "exec"), namespace)
    evaluator = namespace["Evaluator"]()
    return evaluator.eval_hardness


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Count Spider hardness labels.")
    parser.add_argument("--spider-dir", type=Path, default=Path("data/spider"))
    parser.add_argument("--official", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/hardness_check.json"))
    args = parser.parse_args(argv)

    report: dict = {
        "measured": True,
        "what": "spider hardness label counts",
        "not_model_accuracy": True,
        "date_utc": utc_now(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "hardware": describe_hardware(),
        "splits": {},
    }
    official = _official_hardness(args.official) if args.official else None
    if args.official:
        report["official_evaluator"] = str(args.official)
    for split in ("train", "dev"):
        examples = load_examples(args.spider_dir, split)
        labels = [eval_hardness(example.get("sql")) for example in examples]
        entry: dict = {"n": len(labels), "counts": dict(Counter(labels))}
        if official is not None:
            mismatches = 0
            for example, label in zip(examples, labels):
                if official(example["sql"]) != label:
                    mismatches += 1
            entry["mismatches_vs_official"] = mismatches
        report["splits"][split] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["splits"], indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
