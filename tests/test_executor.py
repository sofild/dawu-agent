"""Tests for the read-only executor against an in-memory-style SQLite source."""

from __future__ import annotations

import sqlite3

import pytest

from dawu_agent.config.loader import DataSourceConfig
from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.connections import ConnectionManager, mask_url
from dawu_agent.data.executor import ReadOnlyExecutor


@pytest.fixture()
def db_path(tmp_path):
    """A small SQLite database with two related tables."""
    path = tmp_path / "shop.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER REFERENCES customers(id),
            amount REAL,
            created_at TEXT
        );
        INSERT INTO customers VALUES (1, 'Alice'), (2, 'Bob');
        INSERT INTO orders VALUES (1, 1, 10.5, '2026-01-01'),
                                 (2, 1, 20.0, '2026-01-02'),
                                 (3, 2, 5.0, '2026-01-03');
        """
    )
    conn.commit()
    conn.close()
    return path


@pytest.fixture()
def stack(db_path, tmp_path):
    manager = ConnectionManager()
    manager.add_source(DataSourceConfig(name="shop", url=f"sqlite:///{db_path}", max_rows=500))
    catalog = DataCatalog(tmp_path / "catalog.db")
    executor = ReadOnlyExecutor(
        manager, catalog=catalog, inline_max_rows=2, results_dir=tmp_path / "results"
    )
    return manager, catalog, executor


class TestReadOnlyEnforcement:
    def test_write_blocked_at_connection_level(self, stack):
        # Even without the guard, the engine itself refuses writes (PRAGMA query_only).
        _manager, _catalog, executor = stack
        engine = executor.manager.get_engine("shop")
        with engine.connect() as conn, pytest.raises(
            Exception, match="[Rr]eadonly|[Rr]ead-only|query_only"
        ):
            conn.exec_driver_sql("DELETE FROM orders")

    def test_guard_rejects_write_before_touching_db(self, stack):
        _manager, catalog, executor = stack
        result = executor.execute("shop", "UPDATE orders SET amount = 0")
        assert not result.ok
        assert "SELECT" in result.error
        assert catalog.list_query_runs("shop")[0]["status"] == "rejected"

    def test_select_returns_rows_and_summary(self, stack):
        _manager, _catalog, executor = stack
        result = executor.execute("shop", "SELECT id, amount FROM orders ORDER BY id")
        assert result.ok
        assert result.row_count == 3
        assert result.columns == ["id", "amount"]
        assert result.summary["amount"]["max"] == 20.0
        assert result.summary["amount"]["count"] == 3

    def test_limit_enforced_and_truncation_reported(self, stack):
        _manager, _catalog, executor = stack
        result = executor.execute("shop", "SELECT id FROM orders", max_rows=2)
        assert result.ok
        assert result.row_count == 2
        assert result.truncated

    def test_unknown_source_is_error(self, stack):
        _manager, _catalog, executor = stack
        result = executor.execute("nope", "SELECT 1")
        assert not result.ok
        assert "Unknown data source" in result.error

    def test_db_error_is_reported_not_raised(self, stack):
        _manager, _catalog, executor = stack
        result = executor.execute("shop", "SELECT * FROM missing_table")
        assert not result.ok
        assert result.error


class TestCatalogIntegration:
    def test_unsurveyed_source_skips_table_checks(self, stack):
        _manager, _catalog, executor = stack
        # Catalog has no tables for this source yet → guard skips existence checks.
        result = executor.execute("shop", "SELECT id FROM orders")
        assert result.ok

    def test_surveyed_source_rejects_unknown_table(self, stack):
        _manager, catalog, executor = stack
        source_id = catalog.ensure_source("shop")
        catalog.upsert_table(source_id, "", "orders")
        result = executor.execute("shop", "SELECT x FROM not_a_table")
        assert not result.ok
        assert "not found" in result.error

    def test_surveyed_source_allows_introspection_objects(self, stack):
        # sqlite_master is never archived by the survey but is a legal SELECT
        # target on a surveyed source (the model uses it to discover tables).
        _manager, catalog, executor = stack
        source_id = catalog.ensure_source("shop")
        catalog.upsert_table(source_id, "", "orders")
        result = executor.execute("shop", "SELECT name FROM sqlite_master WHERE type = 'table'")
        assert result.ok
        assert {"orders", "customers"} <= {row["name"] for row in result.rows}

    def test_run_ledger_records_success_and_error(self, stack):
        _manager, catalog, executor = stack
        executor.execute("shop", "SELECT 1")
        executor.execute("shop", "SELECT * FROM missing_table")
        runs = catalog.list_query_runs("shop")
        statuses = {r["status"] for r in runs}
        assert statuses == {"ok", "error"}


class TestSpillAndLedger:
    def test_large_result_spilled_to_csv(self, stack):
        _manager, _catalog, executor = stack
        result = executor.execute("shop", "SELECT id FROM orders")  # 3 rows > inline_max 2
        assert result.ok
        assert result.spilled_path is not None
        with open(result.spilled_path, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
        assert lines[0] == "id" and len(lines) == 4

    def test_small_result_not_spilled(self, stack):
        _manager, _catalog, executor = stack
        result = executor.execute("shop", "SELECT id FROM orders LIMIT 1")
        assert result.ok
        assert result.spilled_path is None

    def test_spill_paths_are_unique_within_the_same_second(self, stack):
        """并行只读工具同源同秒落盘时不能互相覆盖。"""
        _manager, _catalog, executor = stack
        first = executor._spill("shop", ["id"], [{"id": 1}])
        second = executor._spill("shop", ["id"], [{"id": 2}])
        assert first != second


class TestConnectionManager:
    def test_mask_url_hides_password(self):
        masked = mask_url("mysql+pymysql://user:secret@host:3306/db")
        assert "secret" not in masked
        assert "***" in masked

    def test_list_sources_masks_urls(self, stack):
        manager, _catalog, _executor = stack
        sources = manager.list_sources()
        assert sources[0]["name"] == "shop"
        assert "password" not in sources[0]["url"]

    def test_test_connection(self, stack):
        manager, _catalog, _executor = stack
        ok, detail = manager.test_connection("shop")
        assert ok, detail

    def test_persist_and_load_sources_store(self, tmp_path):
        from dawu_agent.config.loader import DataSourceConfig

        manager = ConnectionManager()
        manager.add_source(
            DataSourceConfig(
                name="runtime_db",
                url="sqlite:///runtime.db",
                description="added via db_connect",
                read_only=True,
            )
        )
        store = tmp_path / "sources.json"
        manager.persist_sources(store)
        assert store.exists()
        payload = store.read_text(encoding="utf-8")
        assert "runtime_db" in payload and "sqlite:///runtime.db" in payload

        reloaded = ConnectionManager()
        assert reloaded.load_from_store(store) == 1
        source = reloaded.get_source("runtime_db")
        assert source.description == "added via db_connect"
        assert source.read_only is True

    def test_config_source_wins_over_store(self, tmp_path):
        from dawu_agent.config.loader import DataConfig, DataSourceConfig

        store = tmp_path / "sources.json"
        store.write_text(
            '{"sources":[{"name":"shop","url":"sqlite:///stale.db"}]}', encoding="utf-8"
        )
        manager = ConnectionManager()
        manager.load_from_config(
            DataConfig(sources=[DataSourceConfig(name="shop", url="sqlite:///fresh.db")])
        )
        assert manager.load_from_store(store) == 0
        assert manager.get_source("shop").url == "sqlite:///fresh.db"

    def test_remove_source_drops_registry_entry(self, stack):
        manager, _catalog, _executor = stack
        manager.remove_source("shop")
        try:
            manager.get_source("shop")
            raise AssertionError("source should have been removed")
        except Exception as exc:  # noqa: BLE001
            assert "Unknown data source" in str(exc)

    def test_dialect_detection(self):
        from dawu_agent.data.connections import dialect_of

        assert dialect_of("sqlite:///x.db") == "sqlite"
        assert dialect_of("postgresql+psycopg://u@h/db") == "postgresql"
        assert dialect_of("mysql+pymysql://u@h/db") == "mysql"
        assert dialect_of("not a url") == ""
