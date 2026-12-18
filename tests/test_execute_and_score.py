import sqlite3

from text2sql.execute import SqliteExecutor, execute_sql
from text2sql.score import score_prediction, summarize


def _build_db(path):
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE singer (name TEXT, age INT)")
    connection.executemany(
        "INSERT INTO singer (name, age) VALUES (?, ?)",
        [("ada", 30), ("grace", 40), ("ada", 30)],
    )
    connection.commit()
    connection.close()


def test_execute_select_and_reject_writes(tmp_path):
    db = tmp_path / "demo.sqlite"
    _build_db(db)
    result = execute_sql(db, "```sql\nSELECT count(*) FROM singer;\n```")
    assert result.ok
    assert result.rows == [(3,)]
    blocked = execute_sql(db, "DELETE FROM singer")
    assert not blocked.ok
    assert blocked.sql is None
    connection = sqlite3.connect(db)
    assert connection.execute("SELECT count(*) FROM singer").fetchone() == (3,)
    connection.close()


def test_latin1_text_still_executes(tmp_path):
    db = tmp_path / "latin1.sqlite"
    connection = sqlite3.connect(db)
    connection.execute("CREATE TABLE players (last_name TEXT)")
    connection.execute("INSERT INTO players (last_name) VALUES (CAST(X'41ED' AS TEXT))")
    connection.commit()
    connection.close()
    result = execute_sql(db, "SELECT last_name FROM players")
    assert result.ok
    assert result.rows == [("Aí",)]


def test_timeout_on_runaway_query(tmp_path):
    db = tmp_path / "demo.sqlite"
    _build_db(db)
    # An aggregate over an infinite recursive CTE never produces a row, so the
    # progress handler has to abort it. A plain SELECT of that CTE would hit
    # the row cap and return a truncated table instead.
    runaway = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
        "SELECT count(*) FROM c"
    )
    result = execute_sql(db, runaway, timeout_s=0.4)
    assert not result.ok
    assert result.timed_out


def test_score_match_mismatch_and_order(tmp_path):
    db = tmp_path / "demo.sqlite"
    _build_db(db)
    with SqliteExecutor(timeout_s=2.0) as executor:
        good = score_prediction("SELECT count(*) FROM singer", "SELECT count(*) FROM singer", db, executor)
        prose = score_prediction(
            "SELECT count(*) FROM singer",
            "Sure:\n```sql\nSELECT count(*) FROM singer;\n```",
            db,
            executor,
        )
        wrong = score_prediction("SELECT count(*) FROM singer", "SELECT 0", db, executor)
        unordered = score_prediction(
            "SELECT name, age FROM singer",
            "SELECT name, age FROM singer ORDER BY age",
            db,
            executor,
        )
        ordered = score_prediction(
            "SELECT name FROM singer ORDER BY name",
            "SELECT name FROM singer ORDER BY name DESC",
            db,
            executor,
        )
        missing = score_prediction("SELECT count(*) FROM singer", "I don't know", db, executor)
    assert good["execution_match"] and good["exact_match"]
    assert prose["execution_match"] and prose["exact_match"]
    assert not wrong["execution_match"] and not wrong["exact_match"]
    assert unordered["execution_match"] and not unordered["exact_match"]
    assert ordered["order_sensitive"]
    assert not ordered["execution_match"]
    assert not missing["execution_match"]
    assert missing["pred_sql"] is None

    summary = summarize(
        [
            {**good, "hardness": "easy"},
            {**wrong, "hardness": "easy"},
            {**ordered, "hardness": "medium"},
        ]
    )
    assert summary["n"] == 3
    assert summary["execution_correct"] == 1
    assert summary["by_hardness"]["easy"]["n"] == 2
    assert summary["n_no_sql"] == 0
