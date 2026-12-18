"""Execute one read-only SQL statement against a SQLite file.

Queries run in a child process. The database URI is ``mode=ro`` and
``PRAGMA query_only`` is on, so a generated statement cannot modify the
Spider files. ``timeout_s`` is enforced inside SQLite and again by the
parent: if the child stops answering, it is killed and the result is a
timeout. Timeouts, SQL errors, and truncated result tables are not matches.
"""

from __future__ import annotations

import base64
import json
import os
import select
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from text2sql.sql_extract import extract_sql


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] | None
    error: str | None
    timed_out: bool
    truncated: bool
    sql: str | None


def _decode_cell(value):
    if isinstance(value, dict) and set(value) == {"__b64__"}:
        return base64.b64decode(value["__b64__"])
    return value


def _decode_rows(rows: list | None) -> list[tuple] | None:
    if rows is None:
        return None
    return [tuple(_decode_cell(cell) for cell in row) for row in rows]


class SqliteExecutor:
    """One child process, reused across queries and restarted after a crash."""

    def __init__(self, timeout_s: float = 5.0, max_rows: int = 100_000):
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self._proc: subprocess.Popen[bytes] | None = None

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    def __enter__(self) -> "SqliteExecutor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _ensure(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        # The child is a fresh interpreter. Pytest adds src/ to the parent
        # sys.path only, so point PYTHONPATH at the package root explicitly.
        package_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = package_root + os.pathsep + env.get("PYTHONPATH", "")
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "text2sql.sqlite_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        return self._proc

    def _kill(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    def execute(self, db_path: Path, sql_text: str | None) -> ExecResult:
        statement = extract_sql(sql_text)
        if statement is None:
            return ExecResult(
                ok=False,
                rows=None,
                error="no read-only SQL statement found",
                timed_out=False,
                truncated=False,
                sql=None,
            )
        request = {
            "db": str(db_path.resolve()),
            "sql": statement,
            "timeout_s": self.timeout_s,
            "max_rows": self.max_rows,
        }
        proc = self._ensure()
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write((json.dumps(request) + "\n").encode())
            proc.stdin.flush()
        except BrokenPipeError:
            self._kill()
            return ExecResult(
                ok=False,
                rows=None,
                error="sqlite worker crashed before the query",
                timed_out=False,
                truncated=False,
                sql=statement,
            )
        # Extra room beyond the SQLite progress-handler timeout so a query
        # that is already aborting can still return its error line.
        readable, _, _ = select.select([proc.stdout], [], [], self.timeout_s + 2.0)
        if not readable:
            self._kill()
            return ExecResult(
                ok=False,
                rows=None,
                error=f"timed out after {self.timeout_s:.1f}s",
                timed_out=True,
                truncated=False,
                sql=statement,
            )
        line = proc.stdout.readline()
        if not line:
            self._kill()
            return ExecResult(
                ok=False,
                rows=None,
                error="sqlite worker exited without a result",
                timed_out=False,
                truncated=False,
                sql=statement,
            )
        try:
            payload = json.loads(line.decode())
        except json.JSONDecodeError as exc:
            self._kill()
            return ExecResult(
                ok=False,
                rows=None,
                error=f"bad worker response: {exc}",
                timed_out=False,
                truncated=False,
                sql=statement,
            )
        return ExecResult(
            ok=bool(payload.get("ok")),
            rows=_decode_rows(payload.get("rows")),
            error=payload.get("error"),
            timed_out=bool(payload.get("timed_out")),
            truncated=bool(payload.get("truncated")),
            sql=statement,
        )


def execute_sql(db_path: Path, sql_text: str | None, timeout_s: float = 5.0) -> ExecResult:
    with SqliteExecutor(timeout_s=timeout_s) as executor:
        return executor.execute(db_path, sql_text)
