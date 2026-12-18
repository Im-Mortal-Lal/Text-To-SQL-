"""Print the results table from JSON files this repo actually wrote.

A metric with no file is reported as not yet measured. Resume figures are
not read from anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(directory: Path) -> list[dict]:
    rows = []
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "measured" in payload:
            payload["_file"] = str(path)
            rows.append(payload)
    return rows


def _fmt_rate(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{value * 100:.2f}%"
    return "not yet measured"


def _fmt_num(value: object, suffix: str = "") -> str:
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    if isinstance(value, int):
        return f"{value}{suffix}"
    return "not yet measured"


def render(directory: Path) -> str:
    rows = _load(directory)
    lines = [
        "| Result | Value | Subset | Date (UTC) | File |",
        "| --- | --- | --- | --- | --- |",
    ]
    if not rows:
        lines.append("| (no result files) | not yet measured |  |  |  |")
    for row in rows:
        date = row.get("date_utc") or ""
        path = row.get("_file") or ""
        subset = row.get("subset_size", row.get("train_examples_written", ""))
        if row.get("smoke_test"):
            if row.get("measured") is False:
                value = f"not measured ({row.get('reason', 'did not run')})"
            else:
                value = (
                    f"n={row.get('n')}, execution matches in this smoke sample "
                    f"{row.get('execution_matches_in_smoke_sample')} "
                    "(not dev accuracy)"
                )
            lines.append(f"| CPU inference smoke test | {value} | {row.get('n', '')} | {date} | `{path}` |")
            continue
        if "gpu_visible" in row:
            value = "CUDA GPU visible" if row["gpu_visible"] else "no CUDA GPU visible"
            lines.append(f"| CUDA GPU check | {value} |  | {date} | `{path}` |")
            continue
        if row.get("measured") is False:
            label = row.get("what") or row.get("metric") or "run"
            lines.append(
                f"| {label} | not yet measured ({row.get('reason', 'not run')}) | {subset} | {date} | `{path}` |"
            )
            continue
        if isinstance(row.get("splits"), dict) and "execution_accuracy" not in row:
            bits = []
            for split, info in row["splits"].items():
                mismatch = info.get("mismatches_vs_official")
                extra = f", official mismatches {mismatch}" if mismatch is not None else ""
                bits.append(f"{split} n={info.get('n')}{extra}")
            lines.append(
                f"| Spider hardness labels | {'; '.join(bits)} |  | {date} | `{path}` |"
            )
            continue
        if "execution_accuracy" in row:
            label = "harness self-check" if row.get("self_check") else "model eval"
            label += f" ({row.get('backend')})"
            value = (
                f"exec {_fmt_rate(row.get('execution_accuracy'))}, "
                f"exact {_fmt_rate(row.get('normalized_exact_match'))}"
            )
            lines.append(f"| {label} | {value} | {subset} of {row.get('split_size', '')} | {date} | `{path}` |")
            continue
        if "train_examples_written" in row:
            tokens = row.get("token_lengths")
            extra = ""
            if isinstance(tokens, dict) and isinstance(tokens.get("train"), dict):
                train_tokens = tokens["train"]
                extra = (
                    f"; train tokens p50={train_tokens.get('p50')}, "
                    f"p99={train_tokens.get('p99')}, max={train_tokens.get('max')}"
                )
            lines.append(
                "| data prep | "
                f"{row['train_examples_written']} train examples, "
                f"{row.get('dev', {}).get('n_examples')} dev examples{extra} | "
                f"{row['train_examples_written']} | {date} | `{path}` |"
            )
            continue
        if row.get("training_ran"):
            lines.append(
                f"| QLoRA training | metrics {json.dumps(row.get('metrics'))} | "
                f"{row.get('train_examples')} | {date} | `{path}` |"
            )
            continue
        if "tokens_per_second" in row or "latency_p50_ms" in row:
            lines.append(
                "| vLLM benchmark | "
                f"{_fmt_num(row.get('tokens_per_second'), ' tok/s')}, "
                f"p50 {_fmt_num(row.get('latency_p50_ms'), ' ms')} | "
                f"{row.get('num_requests')} requests, concurrency {row.get('concurrency')} | "
                f"{date} | `{path}` |"
            )
            continue
        lines.append(f"| {row.get('what', 'result')} | measured | {subset} | {date} | `{path}` |")

    lines.extend(
        [
            "",
            "Runs with no file in this directory are not yet measured. That includes any",
            "base-model accuracy, fine-tuned accuracy, hosted-model accuracy, training",
            "loss, and serving latency that the table above does not list as a model eval,",
            "a completed training summary, or a benchmark.",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render a results table from measured JSON files.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    print(render(args.results_dir))


if __name__ == "__main__":
    main(sys.argv[1:])
