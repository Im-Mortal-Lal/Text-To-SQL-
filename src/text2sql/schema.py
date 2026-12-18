"""Render a Spider SQLite file as CREATE TABLE statements."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import quote


def sqlite_uri(db_path: Path) -> str:
    resolved = db_path.resolve()
    return "file:" + quote(str(resolved)) + "?mode=ro"


def render_schema(db_path: Path) -> str:
    """Return deterministic CREATE TABLE text for every user table.

    Tables are ordered by name so the same database always produces the same
    prompt. SQLite's own ``sql`` column already includes primary keys and
    foreign keys for the Spider files.
    """
    connection = sqlite3.connect(sqlite_uri(db_path), uri=True)
    try:
        rows = connection.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
            "ORDER BY name"
        ).fetchall()
    finally:
        connection.close()
    statements = [str(row[0]).strip().rstrip(";") for row in rows if row[0]]
    if not statements:
        return ""
    return ";\n\n".join(statements) + ";"
