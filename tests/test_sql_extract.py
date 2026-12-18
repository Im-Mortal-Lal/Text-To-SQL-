from text2sql.sql_extract import extract_sql, split_statements, strip_sql_comments


def test_plain_select():
    assert extract_sql("SELECT count(*) FROM singer") == "SELECT count(*) FROM singer"


def test_with_query():
    sql = "WITH c AS (SELECT 1 AS x) SELECT x FROM c"
    assert extract_sql(sql) == sql


def test_fenced_sql_and_trailing_prose():
    text = "Here is the query:\n```sql\nSELECT name FROM singer;\n```\nThis lists names."
    assert extract_sql(text) == "SELECT name FROM singer"


def test_fence_without_language():
    assert extract_sql("```\nSELECT 1\n```") == "SELECT 1"


def test_prose_before_select():
    assert extract_sql("The answer is SELECT age FROM head WHERE age > 56") == (
        "SELECT age FROM head WHERE age > 56"
    )


def test_keeps_only_the_first_statement():
    text = "SELECT a FROM t; DROP TABLE t;"
    assert extract_sql(text) == "SELECT a FROM t"


def test_semicolon_inside_string_is_not_a_split():
    text = "SELECT 'a;b' FROM t; DELETE FROM t"
    assert extract_sql(text) == "SELECT 'a;b' FROM t"


def test_rejects_writes_and_ddl():
    for statement in (
        "DROP TABLE singer",
        "DELETE FROM singer",
        "INSERT INTO singer VALUES (1)",
        "UPDATE singer SET age = 1",
        "PRAGMA table_info(singer)",
    ):
        assert extract_sql(statement) is None


def test_empty_and_none():
    assert extract_sql("") is None
    assert extract_sql("   ") is None
    assert extract_sql(None) is None
    assert extract_sql("I cannot answer that.") is None


def test_comments_are_removed_before_the_keyword_check():
    text = "-- note\nSELECT 1 /* trailing */ FROM t"
    extracted = extract_sql(text)
    assert extracted.startswith("SELECT 1")
    assert "note" not in extracted
    assert "trailing" not in extracted
    assert "FROM t" in extracted


def test_strip_comments_keeps_quoted_dashes():
    cleaned = strip_sql_comments("SELECT '--' AS dash -- comment")
    assert "'--'" in cleaned
    assert "comment" not in cleaned


def test_split_statements_preserves_quoted_semicolon():
    assert split_statements("SELECT ';'; SELECT 2") == ["SELECT ';'", "SELECT 2"]
