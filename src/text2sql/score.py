"""Score one predicted completion against a gold SQL query."""

from __future__ import annotations

from pathlib import Path

from text2sql.compare import exact_match, gold_requires_order, result_sets_equal
from text2sql.execute import ExecResult, SqliteExecutor
from text2sql.sql_extract import extract_sql


def score_prediction(
    gold_sql: str,
    predicted_text: str | None,
    db_path: Path,
    executor: SqliteExecutor,
) -> dict:
    """Score one example.

    ``execution_match`` is true only when both queries run, neither result is
    truncated, and the result tables match. A gold query that fails to run is
    recorded as ``gold_ok=False``. The headline accuracy still counts that
    example as incorrect, and the summary also reports how many gold queries
    failed so a broken database is visible.
    """
    predicted_sql = extract_sql(predicted_text)
    gold_result: ExecResult = executor.execute(db_path, gold_sql)
    pred_result: ExecResult = executor.execute(db_path, predicted_text)
    order_sensitive = gold_requires_order(gold_sql)
    execution_match = False
    if (
        gold_result.ok
        and pred_result.ok
        and not gold_result.truncated
        and not pred_result.truncated
        and gold_result.rows is not None
        and pred_result.rows is not None
    ):
        execution_match = result_sets_equal(
            gold_result.rows,
            pred_result.rows,
            order_sensitive=order_sensitive,
        )
    return {
        "pred_sql": predicted_sql,
        "exact_match": exact_match(gold_sql, predicted_sql),
        "execution_match": execution_match,
        "order_sensitive": order_sensitive,
        "gold_ok": gold_result.ok and not gold_result.truncated,
        "gold_error": None if gold_result.ok else gold_result.error,
        "pred_ok": pred_result.ok and not pred_result.truncated,
        "pred_error": None if pred_result.ok else pred_result.error,
        "timed_out": bool(pred_result.timed_out or gold_result.timed_out),
        "truncated": bool(pred_result.truncated or gold_result.truncated),
    }


def summarize(example_scores: list[dict]) -> dict:
    total = len(example_scores)
    gold_ok = [row for row in example_scores if row["gold_ok"]]
    exec_correct = sum(1 for row in example_scores if row["execution_match"])
    exact_correct = sum(1 for row in example_scores if row["exact_match"])
    by_hardness: dict[str, dict[str, int]] = {}
    for row in example_scores:
        bucket = by_hardness.setdefault(
            row.get("hardness") or "unknown",
            {"n": 0, "execution_correct": 0, "exact_correct": 0},
        )
        bucket["n"] += 1
        bucket["execution_correct"] += int(row["execution_match"])
        bucket["exact_correct"] += int(row["exact_match"])
    hardness_rates = {}
    for name, bucket in sorted(by_hardness.items()):
        n = bucket["n"]
        hardness_rates[name] = {
            "n": n,
            "execution_accuracy": (bucket["execution_correct"] / n) if n else None,
            "normalized_exact_match": (bucket["exact_correct"] / n) if n else None,
        }
    gold_ok_n = len(gold_ok)
    exec_on_gold_ok = sum(1 for row in gold_ok if row["execution_match"])
    return {
        "n": total,
        "execution_correct": exec_correct,
        "execution_accuracy": (exec_correct / total) if total else None,
        "normalized_exact_match_correct": exact_correct,
        "normalized_exact_match": (exact_correct / total) if total else None,
        "n_gold_ok": gold_ok_n,
        "n_gold_error": total - gold_ok_n,
        "execution_accuracy_on_executable_gold": (
            (exec_on_gold_ok / gold_ok_n) if gold_ok_n else None
        ),
        "n_pred_error": sum(1 for row in example_scores if not row["pred_ok"]),
        "n_timeout": sum(1 for row in example_scores if row["timed_out"]),
        "n_no_sql": sum(1 for row in example_scores if row["pred_sql"] is None),
        "n_truncated": sum(1 for row in example_scores if row["truncated"]),
        "by_hardness": hardness_rates,
    }
