"""Tests for the SQLite asset catalog (L3 data-context layer)."""

from __future__ import annotations

import pytest

from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.dialects.base import ColumnMeta


@pytest.fixture()
def catalog(tmp_path):
    return DataCatalog(tmp_path / "catalog.db")


class TestSources:
    def test_ensure_source_is_idempotent(self, catalog):
        first = catalog.ensure_source("crm", "postgresql", "postgresql://h/db", "CRM 主库")
        second = catalog.ensure_source("crm", "postgresql", "postgresql://h/db")
        assert first == second
        sources = catalog.list_sources()
        assert len(sources) == 1
        assert sources[0]["description"] == "CRM 主库"

    def test_mark_surveyed(self, catalog):
        catalog.ensure_source("crm")
        assert catalog.list_sources()[0]["surveyed_at"] is None
        catalog.mark_surveyed("crm")
        assert catalog.list_sources()[0]["surveyed_at"]


class TestTablesAndColumns:
    def test_upsert_table_and_columns(self, catalog):
        sid = catalog.ensure_source("shop")
        tid = catalog.upsert_table(sid, "", "orders", comment="订单", row_estimate=100)
        assert catalog.upsert_table(sid, "", "orders") == tid
        catalog.upsert_column(tid, ColumnMeta(name="id", type="INTEGER", primary_key=True))
        catalog.upsert_column(tid, ColumnMeta(name="amount", type="REAL"), pii=True)

        cols = catalog.get_table_columns("shop", "", "orders")
        assert [c["name"] for c in cols] == ["id", "amount"]
        assert cols[0]["primary_key"] == 1
        assert cols[1]["pii"] == 1

    def test_resurvey_preserves_semantic_role_and_pii(self, catalog):
        sid = catalog.ensure_source("shop")
        tid = catalog.upsert_table(sid, "", "orders")
        catalog.upsert_column(tid, ColumnMeta(name="phone"), semantic_role="contact", pii=True)
        # Re-survey without semantic info: previous knowledge must survive.
        catalog.upsert_column(tid, ColumnMeta(name="phone"))
        col = catalog.get_table_columns("shop", "", "orders")[0]
        assert col["semantic_role"] == "contact"
        assert col["pii"] == 1

    def test_get_table_columns_unknown_table_returns_none(self, catalog):
        catalog.ensure_source("shop")
        catalog.upsert_table(catalog.get_source_id("shop"), "", "orders")
        assert catalog.get_table_columns("shop", "", "orders") is not None
        assert catalog.get_table_columns("shop", "", "ghost") is None
        assert catalog.get_table_columns("ghost_source", "", "x") is None

    def test_list_tables_empty_for_unknown_source(self, catalog):
        assert catalog.list_tables("nope") == []


class TestSearch:
    def test_search_by_table_name_and_comment(self, catalog):
        sid = catalog.ensure_source("shop")
        tid = catalog.upsert_table(sid, "", "orders", comment="订单表")
        catalog.upsert_column(tid, ColumnMeta(name="amount", comment="订单金额"))
        assert catalog.search("订单")[0]["table_name"] == "orders"
        assert catalog.search("amount")[0]["column_name"] == "amount"
        assert catalog.search("不存在的词") == []

    def test_search_scoped_to_source(self, catalog):
        sid = catalog.ensure_source("a")
        catalog.upsert_table(sid, "", "orders")
        other = catalog.ensure_source("b")
        catalog.upsert_table(other, "", "orders")
        hits = catalog.search("orders", source_name="b")
        assert {h["table_name"] for h in hits} == {"orders"}


class TestRelationships:
    def test_upsert_then_confirm_keeps_human_decision(self, catalog):
        sid = catalog.ensure_source("shop")
        rid = catalog.upsert_relationship(
            sid, ("", "orders", ["customer_id"]), ("", "customers", ["id"]),
            "n:1", 0.9, [{"kind": "fk"}],
        )
        catalog.set_relationship_status(rid, "confirmed", "alice")
        # Re-survey upserts the same relationship: must not touch the decision.
        catalog.upsert_relationship(
            sid, ("", "orders", ["customer_id"]), ("", "customers", ["id"]),
            "n:1", 0.95, [{"kind": "fk"}],
        )
        rel = catalog.list_relationships("shop")[0]
        assert rel["status"] == "confirmed"
        assert rel["confirmed_by"] == "alice"
        assert rel["confidence"] == 0.9  # evidence untouched after confirmation

    def test_invalid_status_rejected(self, catalog):
        with pytest.raises(ValueError, match="invalid relationship status"):
            catalog.set_relationship_status(1, "maybe")

    def test_graph_expand_one_hop(self, catalog):
        sid = catalog.ensure_source("shop")
        catalog.upsert_relationship(
            sid, ("", "orders", ["customer_id"]), ("", "customers", ["id"]),
            "n:1", 0.9, [],
        )
        related = catalog.graph_expand("shop", "", "orders")
        assert {r["dst_table"] for r in related} == {"customers"}
        assert catalog.graph_expand("shop", "", "unrelated") == []


class TestSemanticAndLedger:
    def test_metric_crud_and_alias_lookup(self, catalog):
        catalog.upsert_metric("gmv", "GMV", ["成交额"], "SUM(amount)")
        found = catalog.find_metric("成交额")
        assert found and found[0]["name"] == "gmv"
        assert catalog.find_metric("不存在的指标") == []

    def test_verified_query_similarity_cjk(self, catalog):
        catalog.add_verified_query("上个月的总GMV是多少", "SELECT 1", "shop")
        hits = catalog.find_similar_queries("上个月总GMV", "shop")
        assert hits and "GMV" in hits[0]["question"]

    def test_query_run_ledger(self, catalog):
        catalog.ensure_source("shop")
        run_id = catalog.record_query_run("shop", "SELECT 1", "ok", rows=1, latency_ms=2)
        runs = catalog.list_query_runs("shop")
        assert runs[0]["id"] == run_id
        assert runs[0]["status"] == "ok"

    def test_data_gaps(self, catalog):
        catalog.ensure_source("shop")
        catalog.add_data_gap("复购率", "shop", missing="无历史订单", action="补数据")
        gaps = catalog.list_data_gaps("shop")
        assert gaps[0]["request"] == "复购率"

    def test_survey_version(self, catalog):
        sid = catalog.ensure_source("shop")
        assert catalog.record_survey_version(sid, "v1", {"tables": 3})
