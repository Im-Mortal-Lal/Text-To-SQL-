"""Compare SQL strings and the tables those queries return.

Execution accuracy is the headline metric. A prediction is correct when the
gold query and the predicted query return the same multiset of rows on the
Spider SQLite database. Row order is ignored unless the gold query's outer
statement has ``ORDER BY``, in which case the row sequence must match too.

Normalized exact match is a separate, stricter string check. It is not the
official Spider exact-set-match score. That official score compares parsed
SQL clauses and, in the public evaluator, ignores literal values. Execution
accuracy keeps the values, because a text-to-SQL model has to copy constants
such as ages and names out of the question.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

from text2sql.sql_extract import split_statements, strip_sql_comments

Row = Sequence[Any]


def normalize_sql(sql: str | None) -> str:
    """Lowercase and collapse whitespace. Quoted text is preserved except for case.

    Case-folding the whole string also folds string literals. ``'English'``
    and ``'english'`` therefore count as the same SQL text. Execution
    comparison does not do that: SQLite itself decides whether those literals
    match.
    """
    if sql is None:
        return ""
    cleaned = strip_sql_comments(sql).strip().rstrip(";").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


def exact_match(gold_sql: str | None, predicted_sql: str | None) -> bool:
    if not gold_sql or not predicted_sql:
        return False
    return normalize_sql(gold_sql) == normalize_sql(predicted_sql)


def _strip_quotes(sql: str) -> str:
    """Replace quoted literals with a space so keywords inside them do not count."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in {"'", '"', "`"}:
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if quote != "`" and i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_parenthesized(sql: str) -> str:
    """Remove parenthesized groups outside quotes, including nested groups."""
    out: list[str] = []
    depth = 0
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in {"'", '"', "`"}:
            quote = ch
            j = i + 1
            while j < n:
                if sql[j] == quote:
                    if quote != "`" and j + 1 < n and sql[j + 1] == quote:
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            if depth == 0:
                out.append(sql[i:j])
            i = j
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if depth == 0:
            out.append(ch)
        i += 1
    return "".join(out)


def gold_requires_order(gold_sql: str) -> bool:
    """True when the outer gold statement contains ``ORDER BY``.

    ``ORDER BY`` inside a subquery is removed with the parenthesized group
    before the check. A subquery sort does not define the outer row order.
    """
    if not gold_sql:
        return False
    statements = split_statements(strip_sql_comments(gold_sql))
    outer = statements[0] if statements else gold_sql
    flattened = _strip_parenthesized(_strip_quotes(outer))
    return re.search(r"\border\s+by\b", flattened, flags=re.IGNORECASE) is not None


def canonical_value(value: Any) -> tuple:
    """Map one cell to a value that can be hashed and compared.

    Integers and floats share a numeric key so ``1`` and ``1.0`` match.
    Floats are rounded to 6 decimal places. Strings are not coerced into
    numbers: the text ``"1"`` is different from the number ``1``.
    """
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", round(float(value), 6))
    if isinstance(value, bytes):
        return ("bytes", value)
    return ("str", str(value))


def _row_key(row: Row) -> tuple:
    return tuple(canonical_value(cell) for cell in row)


def result_sets_equal(
    gold_rows: Sequence[Row] | None,
    predicted_rows: Sequence[Row] | None,
    *,
    order_sensitive: bool,
) -> bool:
    """Compare two result tables.

    Without ``order_sensitive``, rows are a multiset: duplicate rows count,
    and permutation does not. With ``order_sensitive``, position matters too.
    ``None`` on either side is a mismatch. Two empty tables match.
    """
    if gold_rows is None or predicted_rows is None:
        return False
    gold_keys = [_row_key(row) for row in gold_rows]
    pred_keys = [_row_key(row) for row in predicted_rows]
    if order_sensitive:
        return gold_keys == pred_keys
    return Counter(gold_keys) == Counter(pred_keys)
