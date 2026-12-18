"""Long-lived SQLite worker used by the eval harness.

The parent process sends one JSON object per line and reads one JSON object
back. Each query opens the database read-only. A progress handler aborts the
query when ``timeout_s`` elapses, and the parent also kills this process if
it stops answering. Generated SQL never shares the parent process.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any


def _encode(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"__b64__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    return value


def _text_factory(raw: bytes | str) -> str:
    """Decode Spider text. A few dev cells are Latin-1, not UTF-8."""
    if isinstance(raw, str):
        return raw
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _run(db: str, sql: str, timeout_s: float, max_rows: int) -> dict:
    from text2sql.schema import sqlite_uri

    started = time.monotonic()
    connection = sqlite3.connect(sqlite_uri(Path(db)), uri=True)
    try:
        connection.text_factory = _text_factory
        connection.execute("PRAGMA query_only = ON")

        def handler() -> int:
            if time.monotonic() - started > timeout_s:
                return 1
            return 0

        connection.set_progress_handler(handler, 1000)
        cursor = connection.execute(sql)
        rows = cursor.fetchmany(max_rows)
        truncated = cursor.fetchone() is not None
        return {
            "ok": True,
            "rows": [_encode(row) for row in rows],
            "truncated": truncated,
            "timed_out": False,
            "error": None,
        }
    except sqlite3.Error as exc:
        message = str(exc)
        timed_out = "interrupt" in message.lower()
        return {
            "ok": False,
            "rows": None,
            "truncated": False,
            "timed_out": timed_out,
            "error": message,
        }
    finally:
        connection.close()


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            payload = _run(
                request["db"],
                request["sql"],
                float(request.get("timeout_s", 5.0)),
                int(request.get("max_rows", 100_000)),
            )
        except Exception as exc:  # noqa: BLE001 - the parent must get a JSON error
            payload = {
                "ok": False,
                "rows": None,
                "truncated": False,
                "timed_out": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        sys.stdout.write(json.dumps(payload) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
