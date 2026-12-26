"""Tests for the SQL static validator (write prevention layer)."""

from __future__ import annotations

import pytest

from dawu_agent.data.sqlguard import GuardResult, SQLGuard


def _resolver_known(schema: str, table: str) -> set[str] | None:
    if table == "orders":
        return {"id", "amount", "customer_id"}
    if table == "customers":
        return {"id", "name"}
    return None


class TestStatementShape:
    def test_plain_select_passes_and_gets_limit(self):
        result = SQLGuard(default_limit=100).validate("SELECT id FROM orders", "sqlite")
        assert result.ok
        assert "LIMIT 100" in result.sql

    def test_with_select_passes(self):
        result = SQLGuard().validate(
            "WITH t AS (SELECT id FROM orders) SELECT * FROM t LIMIT 5", "sqlite"
        )
        assert result.ok

    def test_union_passes(self):
        result = SQLGuard().validate("SELECT 1 UNION SELECT 2", "sqlite")
        assert result.ok

    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO orders VALUES (1)",
            "UPDATE orders SET amount = 0",
            "DELETE FROM orders",
            "DROP TABLE orders",
            "CREATE TABLE x (a INT)",
            "ALTER TABLE orders ADD COLUMN x INT",
            "TRUNCATE TABLE orders",
            "GRANT ALL ON orders TO public",
        ],
    )
    def test_write_statements_rejected(self, sql: str):
        result = SQLGuard().validate(sql, "sqlite")
        assert not result.ok
        assert any("SELECT" in e for e in result.errors)

    def test_multi_statement_rejected_even_when_second_is_write(self):
        result = SQLGuard().validate("SELECT 1; DROP TABLE orders", "sqlite")
        assert not result.ok
        assert "exactly one statement" in result.errors[0]

    def test_trailing_semicolon_single_statement_allowed(self):
        result = SQLGuard().validate("SELECT 1;", "sqlite")
        assert result.ok

    def test_pragma_rejected(self):
        result = SQLGuard().validate("PRAGMA table_info(orders)", "sqlite")
        assert not result.ok

    def test_empty_sql_rejected(self):
        assert not SQLGuard().validate("   ", "sqlite").ok

    def test_unparseable_rejected(self):
        result = SQLGuard().validate("SELECT FROM WHERE", "sqlite")
        assert not result.ok
        assert "parse error" in result.errors[0]


class TestDangerousFunctions:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT SLEEP(10) FROM orders",
            "SELECT pg_sleep(10)",
            "SELECT LOAD_FILE('/etc/passwd')",
            "SELECT xp_cmdshell('dir')",
        ],
    )
    def test_denied_functions_rejected(self, sql: str):
        result = SQLGuard().validate(sql, "sqlite")
        assert not result.ok
        assert any("not allowed" in e for e in result.errors)

    def test_select_into_rejected(self):
        result = SQLGuard().validate("SELECT * INTO new_table FROM orders", "tsql")
        assert not result.ok
        assert "INTO" in " ".join(result.errors)


class TestCatalogChecks:
    def test_unknown_table_rejected_when_resolver_provided(self):
        guard = SQLGuard(table_resolver=_resolver_known)
        result = guard.validate("SELECT x FROM unknown_table", "sqlite")
        assert not result.ok
        assert any("not found" in e for e in result.errors)

    def test_known_table_passes(self):
        guard = SQLGuard(table_resolver=_resolver_known)
        result = guard.validate("SELECT amount FROM orders", "sqlite")
        assert result.ok

    def test_unknown_column_warns_but_passes(self):
        guard = SQLGuard(table_resolver=_resolver_known)
        result = guard.validate("SELECT nonexistent_col FROM orders", "sqlite")
        assert result.ok
        assert any("nonexistent_col" in w for w in result.warnings)

    def test_cte_name_not_treated_as_physical_table(self):
        guard = SQLGuard(table_resolver=_resolver_known)
        sql = "WITH c AS (SELECT id FROM orders) SELECT id FROM c"
        result = guard.validate(sql, "sqlite")
        assert result.ok

    def test_subquery_alias_not_flagged_as_unknown_column(self):
        guard = SQLGuard(table_resolver=_resolver_known)
        sql = "SELECT total FROM (SELECT SUM(amount) AS total FROM orders) s"
        result = guard.validate(sql, "sqlite")
        assert result.ok
        assert not any("total" in w for w in result.warnings)


class TestLimitEnforcement:
    def test_missing_limit_auto_wrapped(self):
        result = SQLGuard(default_limit=50).validate("SELECT id FROM t", "sqlite")
        assert result.ok
        assert result.sql.endswith("LIMIT 50")
        assert any("auto-applied" in w for w in result.warnings)

    def test_existing_limit_within_cap_untouched(self):
        result = SQLGuard(default_limit=500).validate("SELECT id FROM t LIMIT 10", "sqlite")
        assert result.ok
        assert "LIMIT 10" in result.sql

    def test_existing_limit_above_cap_rewritten(self):
        result = SQLGuard(default_limit=100).validate("SELECT id FROM t LIMIT 5000", "sqlite")
        assert result.ok
        assert "LIMIT 100" in result.sql
        assert "5000" not in result.sql

    def test_guard_result_dataclass_defaults(self):
        result = GuardResult(ok=True, sql="SELECT 1")
        assert result.errors == [] and result.warnings == [] and result.tables == []
