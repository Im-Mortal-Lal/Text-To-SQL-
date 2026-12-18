"""Pull one read-only SQL statement out of a model completion.

Models wrap SQL in markdown fences, add a sentence before the query, or
keep talking after the semicolon. The eval harness scores only the first
SELECT or WITH statement. Writes, DDL, and multiple statements are rejected
before they ever reach SQLite.
"""

from __future__ import annotations

import re

_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_WORD = re.compile(r"[A-Za-z_]+")


def strip_sql_comments(sql: str) -> str:
    """Drop ``--`` and ``/* */`` comments, leaving quoted text intact."""
    out: list[str] = []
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
            out.append(sql[i:j])
            i = j
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            newline = sql.find("\n", i)
            if newline < 0:
                break
            out.append("\n")
            i = newline + 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            if end < 0:
                break
            out.append(" ")
            i = end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def split_statements(sql: str) -> list[str]:
    """Split on semicolons that are not inside quotes."""
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in {"'", '"', "`"}:
            quote = ch
            buf.append(ch)
            i += 1
            while i < n:
                buf.append(sql[i])
                if sql[i] == quote:
                    if quote != "`" and i + 1 < n and sql[i + 1] == quote:
                        buf.append(sql[i + 1])
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == ";":
            statement = "".join(buf).strip()
            if statement:
                parts.append(statement)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _first_keyword(statement: str) -> str | None:
    match = _WORD.match(statement.lstrip())
    if match is None:
        return None
    return match.group(0).lower()


def extract_sql(text: str | None) -> str | None:
    """Return the first read-only SQL statement, or ``None``.

    A statement is accepted only when its first keyword is ``SELECT`` or
    ``WITH``. Anything else, including ``INSERT``, ``UPDATE``, ``DELETE``,
    ``DROP``, and ``PRAGMA``, returns ``None``.
    """
    if text is None:
        return None
    raw = text.strip()
    if not raw:
        return None

    fenced = [match.group(1).strip() for match in _FENCE.finditer(raw)]
    candidates = fenced or [raw]
    for candidate in candidates:
        cleaned = strip_sql_comments(candidate)
        match = re.search(r"\b(with|select)\b", cleaned, flags=re.IGNORECASE)
        if match is None:
            continue
        statements = split_statements(cleaned[match.start() :])
        if not statements:
            continue
        first = statements[0].strip()
        if _first_keyword(first) not in {"select", "with"}:
            continue
        return first
    return None
