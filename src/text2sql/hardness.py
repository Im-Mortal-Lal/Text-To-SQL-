"""Spider difficulty labels from the parsed ``sql`` object.

The buckets follow the component counts in the public Spider evaluator
(``eval_hardness`` in the Yale ``evaluation.py`` script shipped with the
dataset). Labels are easy, medium, hard, or extra. They describe the gold
query, not whether a model got it right.

The component counts are intentionally the same as that script, including
how it walks the ``having`` list. Re-implementing the walk here keeps the
package free of the original evaluator's parser dependencies. If the parsed
object is missing or shaped unexpectedly, the label is ``unknown``.
"""

from __future__ import annotations

from typing import Any

# WHERE_OPS from the public Spider evaluator. ``like`` is index 9.
_LIKE_OP = 9


def _count_agg(units: list[Any]) -> int:
    count = 0
    for unit in units:
        # Official has_agg: unit[0] != 0. Booleans compare equal to 0/1,
        # and a bare 'and'/'or' string counts because its first character
        # is not 0. That matches the public script.
        if unit[0] != 0:
            count += 1
    return count


def _nested_sqls(sql: dict) -> list[dict]:
    nested: list[dict] = []
    cond_units = sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]
    for cond_unit in cond_units:
        for value in (cond_unit[3], cond_unit[4]):
            if isinstance(value, dict):
                nested.append(value)
    for key in ("intersect", "except", "union"):
        if sql.get(key) is not None:
            nested.append(sql[key])
    return nested


def count_component1(sql: dict) -> int:
    count = 0
    if len(sql["where"]) > 0:
        count += 1
    if len(sql["groupBy"]) > 0:
        count += 1
    if len(sql["orderBy"]) > 0:
        count += 1
    if sql["limit"] is not None:
        count += 1
    table_units = sql["from"]["table_units"]
    if len(table_units) > 0:
        count += len(table_units) - 1
    connectors = sql["from"]["conds"][1::2] + sql["where"][1::2] + sql["having"][1::2]
    count += sum(1 for token in connectors if token == "or")
    cond_units = sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]
    count += sum(1 for cond_unit in cond_units if cond_unit[1] == _LIKE_OP)
    return count


def count_component2(sql: dict) -> int:
    return len(_nested_sqls(sql))


def count_others(sql: dict) -> int:
    count = 0
    agg_count = _count_agg(sql["select"][1])
    agg_count += _count_agg(sql["where"][::2])
    agg_count += _count_agg(sql["groupBy"])
    if len(sql["orderBy"]) > 0:
        order_units = sql["orderBy"][1]
        pieces = [unit[1] for unit in order_units if unit[1]] + [
            unit[2] for unit in order_units if unit[2]
        ]
        agg_count += _count_agg(pieces)
    agg_count += _count_agg(sql["having"])
    if agg_count > 1:
        count += 1
    if len(sql["select"][1]) > 1:
        count += 1
    if len(sql["where"]) > 1:
        count += 1
    if len(sql["groupBy"]) > 1:
        count += 1
    return count


def eval_hardness(sql: dict | None) -> str:
    """Return easy, medium, hard, extra, or unknown."""
    if not isinstance(sql, dict):
        return "unknown"
    try:
        comp1 = count_component1(sql)
        comp2 = count_component2(sql)
        others = count_others(sql)
    except (KeyError, IndexError, TypeError):
        return "unknown"

    if comp1 <= 1 and others == 0 and comp2 == 0:
        return "easy"
    if (others <= 2 and comp1 <= 1 and comp2 == 0) or (comp1 <= 2 and others < 2 and comp2 == 0):
        return "medium"
    if (
        (others > 2 and comp1 <= 2 and comp2 == 0)
        or (2 < comp1 <= 3 and others <= 2 and comp2 == 0)
        or (comp1 <= 1 and others == 0 and comp2 <= 1)
    ):
        return "hard"
    return "extra"
