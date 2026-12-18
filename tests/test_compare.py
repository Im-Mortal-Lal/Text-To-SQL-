from text2sql.compare import exact_match, gold_requires_order, normalize_sql, result_sets_equal


def test_normalize_collapses_case_and_whitespace():
    assert normalize_sql("  SELECT   a\nFROM t ; ") == normalize_sql("select a from t")
    assert exact_match("SELECT a FROM t;", "select   a from t")


def test_exact_match_rejects_different_sql_and_missing_sql():
    assert not exact_match("SELECT a FROM t", "SELECT b FROM t")
    assert not exact_match("SELECT a FROM t", None)
    assert not exact_match("SELECT a FROM t", "no sql here")


def test_multiset_ignores_order_and_keeps_duplicates():
    gold = [("a",), ("a",), ("b",)]
    same = [("b",), ("a",), ("a",)]
    missing_dup = [("a",), ("b",)]
    assert result_sets_equal(gold, same, order_sensitive=False)
    assert not result_sets_equal(gold, missing_dup, order_sensitive=False)


def test_order_sensitive_comparison():
    gold = [("a",), ("b",)]
    flipped = [("b",), ("a",)]
    assert result_sets_equal(gold, flipped, order_sensitive=False)
    assert not result_sets_equal(gold, flipped, order_sensitive=True)
    assert result_sets_equal(gold, gold, order_sensitive=True)


def test_empty_tables_match_and_none_does_not():
    assert result_sets_equal([], [], order_sensitive=False)
    assert not result_sets_equal(None, [], order_sensitive=False)
    assert not result_sets_equal([(1,)], [], order_sensitive=False)


def test_numeric_tolerance_and_string_distinction():
    assert result_sets_equal([(1,)], [(1.0,)], order_sensitive=False)
    assert result_sets_equal([(1.0000001,)], [(1.0,)], order_sensitive=False)
    assert not result_sets_equal([(1.0,)], [("1",)], order_sensitive=False)
    assert result_sets_equal([(None,)], [(None,)], order_sensitive=False)
    assert not result_sets_equal([(None,)], [(0,)], order_sensitive=False)


def test_bytes_and_bools():
    assert result_sets_equal([(b"ab",)], [(b"ab",)], order_sensitive=False)
    assert not result_sets_equal([(b"ab",)], [(b"cd",)], order_sensitive=False)
    assert not result_sets_equal([(True,)], [(1,)], order_sensitive=False)


def test_order_by_detection_ignores_subqueries_and_strings():
    assert gold_requires_order("SELECT name FROM singer ORDER BY name")
    assert gold_requires_order("select name from singer order    by age desc")
    assert not gold_requires_order(
        "SELECT name FROM singer WHERE id IN (SELECT id FROM singer ORDER BY age)"
    )
    assert not gold_requires_order("SELECT name FROM singer WHERE name = 'order by'")
    assert not gold_requires_order("SELECT name FROM singer")
