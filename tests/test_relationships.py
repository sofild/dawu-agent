"""Tests for relationship inference (explicit FK, naming, containment, dedupe)."""

from __future__ import annotations

import sqlite3

import pytest

from dawu_agent.config.loader import DataSourceConfig
from dawu_agent.data.connections import ConnectionManager
from dawu_agent.data.dialects import get_adapter
from dawu_agent.data.dialects.base import DialectAdapter
from dawu_agent.data.relationships import infer_relationships


def _build_db(path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, phone TEXT);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER REFERENCES customers(id),
            warehouse_code TEXT,
            amount REAL
        );
        -- No declared FK: only the naming convention `warehouse_code -> warehouses` links it.
        CREATE TABLE warehouses (code TEXT PRIMARY KEY, city TEXT);
        CREATE TABLE payments (
            id INTEGER PRIMARY KEY,
            order_id INTEGER,
            paid REAL
        );
        INSERT INTO customers VALUES (1, 'Alice', '13800000001'), (2, 'Bob', '13800000002');
        INSERT INTO warehouses VALUES ('WH1', 'Wuhan'), ('WH2', 'Xian');
        INSERT INTO orders VALUES (1, 1, 'WH1', 10.0), (2, 2, 'WH2', 20.0);
        -- payment.order_id values do NOT appear in orders.id -> naming match must be demoted.
        INSERT INTO payments VALUES (1, 101, 1.0), (2, 202, 2.0);
        """
    )
    conn.commit()
    conn.close()


@pytest.fixture()
def inferred(tmp_path):
    path = tmp_path / "rel.db"
    _build_db(path)
    manager = ConnectionManager()
    manager.add_source(DataSourceConfig(name="rel", url=f"sqlite:///{path}"))
    adapter = get_adapter(DialectAdapter.dialect_of(f"sqlite:///{path}"))
    with manager.get_engine("rel").connect() as conn:
        tables = adapter.list_tables(conn)
        for table in tables:
            table.columns = adapter.get_columns(conn, table.schema, table.name)
        return {c.key(): c for c in infer_relationships(conn, adapter, tables)}


class TestRelationshipInference:
    def test_explicit_fk_has_full_confidence(self, inferred):
        fk = inferred[("", "orders", ("customer_id",), "", "customers", ("id",))]
        assert fk.confidence == 1.0
        assert any(e["kind"] == "explicit_fk" for e in fk.evidence)

    def test_naming_match_is_boosted_by_value_containment(self, inferred):
        named = inferred[("", "orders", ("warehouse_code",), "", "warehouses", ("code",))]
        assert 0.55 < named.confidence <= 0.85
        kinds = [e["kind"] for e in named.evidence]
        assert "naming" in kinds and "references_primary_key" in kinds
        assert any(e["kind"] == "value_containment" and e["rate"] >= 0.9 for e in named.evidence)

    def test_naming_match_without_containment_is_demoted(self, inferred):
        weak = inferred[("", "payments", ("order_id",), "", "orders", ("id",))]
        assert weak.confidence <= 0.45
        assert any(e["kind"] == "value_containment" and e["rate"] < 0.9 for e in weak.evidence)

    def test_no_self_relationship_and_sorted_by_confidence(self, inferred):
        assert all(key[1] != key[4] for key in inferred)
        confidences = [c.confidence for c in inferred.values()]
        assert confidences == sorted(confidences, reverse=True)
