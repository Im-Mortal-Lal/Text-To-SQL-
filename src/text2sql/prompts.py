"""Chat prompts for Spider text-to-SQL.

Training and evaluation use this same text. The schema is the SQLite
``CREATE TABLE`` statements for the example's database, including primary
keys and foreign keys as SQLite stored them. The assistant turn is present
only when a gold SQL string is provided (training). Eval messages stop after
the user turn so the model has to produce the query.
"""

from __future__ import annotations

from text2sql import PROMPT_VERSION

SYSTEM_PROMPT = (
    "You are a text-to-SQL translator for SQLite. "
    "You are given a database schema and a question. "
    "Write one SQLite query that answers the question. "
    "Use only tables and columns from the schema. "
    "Return only the SQL query, with no explanation and no markdown."
)


def build_user_content(schema: str, question: str, db_id: str | None = None) -> str:
    header = f"Database: {db_id}\n\n" if db_id else ""
    return f"{header}Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"


def build_messages(
    schema: str,
    question: str,
    sql: str | None = None,
    db_id: str | None = None,
) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(schema, question, db_id=db_id)},
    ]
    if sql is not None:
        messages.append({"role": "assistant", "content": sql.strip()})
    return messages


def prompt_version() -> str:
    return PROMPT_VERSION
