import sqlite3

from text2sql.hardness import eval_hardness
from text2sql.prompts import SYSTEM_PROMPT, build_messages
from text2sql.schema import render_schema


def _sql(
    n_tables=1,
    where=None,
    select_aggs=None,
    group_by=0,
    order=False,
    limit=None,
    nested=None,
):
    aggs = select_aggs or [0]
    select_units = [[agg, [0, [0, 1, False], None]] for agg in aggs]
    return {
        "select": [False, select_units],
        "from": {
            "table_units": [["table_unit", index] for index in range(n_tables)],
            "conds": [],
        },
        "where": [] if where is None else where,
        "groupBy": [[0, index, False] for index in range(group_by)],
        "having": [],
        "orderBy": ["asc", [[0, [0, 1, False], None]]] if order else [],
        "limit": limit,
        "intersect": nested,
        "except": None,
        "union": None,
    }


def _cond():
    return [False, 2, [0, [0, 1, False], None], 1, None]


def test_hardness_buckets():
    assert eval_hardness(_sql()) == "easy"
    assert eval_hardness(_sql(where=[_cond()])) == "easy"
    assert eval_hardness(_sql(where=[_cond(), "and", _cond()])) == "medium"
    assert eval_hardness(_sql(n_tables=3)) == "medium"
    assert eval_hardness(_sql(nested=_sql())) == "hard"
    subquery = [False, 2, [0, [0, 1, False], None], _sql(), None]
    assert eval_hardness(_sql(where=[subquery], nested=_sql())) == "extra"
    assert eval_hardness(None) == "unknown"
    assert eval_hardness({"select": []}) == "unknown"


def test_messages_include_schema_and_hide_gold_at_eval():
    schema = 'CREATE TABLE singer ("name" text);'
    train = build_messages(schema, "How many singers?", sql="SELECT count(*) FROM singer", db_id="concert")
    infer = build_messages(schema, "How many singers?", db_id="concert")
    assert [message["role"] for message in train] == ["system", "user", "assistant"]
    assert [message["role"] for message in infer] == ["system", "user"]
    assert train[0]["content"] == SYSTEM_PROMPT
    assert "CREATE TABLE singer" in train[1]["content"]
    assert "How many singers?" in train[1]["content"]
    assert "Database: concert" in train[1]["content"]
    assert train[2]["content"] == "SELECT count(*) FROM singer"
    assert "SELECT count(*)" not in infer[1]["content"]


def test_schema_render_includes_keys(tmp_path):
    db = tmp_path / "keys.sqlite"
    connection = sqlite3.connect(db)
    connection.executescript(
        """
        CREATE TABLE stadium (
          "Stadium_ID" int PRIMARY KEY,
          "Name" text
        );
        CREATE TABLE concert (
          "concert_ID" int PRIMARY KEY,
          "Stadium_ID" int,
          FOREIGN KEY ("Stadium_ID") REFERENCES stadium("Stadium_ID")
        );
        """
    )
    connection.close()
    schema = render_schema(db)
    assert schema.index("CREATE TABLE concert") < schema.index("CREATE TABLE stadium")
    assert 'PRIMARY KEY' in schema
    assert 'FOREIGN KEY ("Stadium_ID")' in schema
