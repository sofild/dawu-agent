"""Tests for metric lookup and the verified-query write path (semantic layer tools)."""

from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest

from dawu_agent.config.loader import DataSourceConfig
from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.connections import ConnectionManager
from dawu_agent.data.context import DataSubsystem
from dawu_agent.data.executor import ReadOnlyExecutor
from dawu_agent.data.knowledge import KnowledgeBase
from dawu_agent.data.semantic_store import MetricDefinition, SemanticStore
from dawu_agent.tools.builtin.db_tools import (
    LookupMetricTool,
    SaveVerifiedQueryTool,
    SearchCatalogTool,
    SearchKnowledgeTool,
)


@pytest.fixture()
def subsystem(tmp_path) -> DataSubsystem:
    db_path = tmp_path / "shop.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, amount REAL, status TEXT);"
        "INSERT INTO orders VALUES (1, 10.0, 'paid'), (2, 5.0, 'paid'), (3, 7.0, 'refunded');"
    )
    conn.commit()
    conn.close()
    manager = ConnectionManager()
    manager.add_source(DataSourceConfig(name="shop", url=f"sqlite:///{db_path}"))
    catalog = DataCatalog(tmp_path / "catalog.db")
    executor = ReadOnlyExecutor(manager, catalog=catalog, results_dir=tmp_path / "results")
    semantic = SemanticStore(tmp_path / "semantic")
    semantic.save_metric(
        MetricDefinition(
            name="gmv",
            display_name="成交总额",
            aliases=["GMV", "销售额"],
            expression="SUM(orders.amount)",
            filters=["orders.status = 'paid'"],
            source="shop",
            grain="order",
        )
    )
    knowledge_dir = tmp_path / "knowledge"
    (knowledge_dir / "shop").mkdir(parents=True)
    (knowledge_dir / "shop" / "rules.md").write_text(
        "# 退款\nGMV 不含退款订单。\n", encoding="utf-8"
    )
    return DataSubsystem(
        manager=manager,
        catalog=catalog,
        executor=executor,
        semantic=semantic,
        knowledge=KnowledgeBase(knowledge_dir),
        base_dir=tmp_path / "archive",
    )


def _run(tool, arguments: dict) -> dict:
    result = asyncio.run(tool.execute(arguments))
    assert result.success, result.error
    return result.data


class TestLookupMetric:
    def test_unique_alias_resolves_with_expression(self, subsystem):
        data = _run(LookupMetricTool(subsystem), {"term": "销售额", "source": "shop"})
        assert data["resolved"] is True
        assert data["metric"]["expression"] == "SUM(orders.amount)"
        assert data["metric"]["filters"] == ["orders.status = 'paid'"]

    def test_ambiguous_term_lists_candidates_instead_of_guessing(self, subsystem):
        subsystem.semantic.save_metric(
            MetricDefinition(
                name="revenue", aliases=["销售额"], expression="SUM(x)", source="shop"
            )
        )
        data = _run(LookupMetricTool(subsystem), {"term": "销售额"})
        assert data["resolved"] is False and data["reason"] == "ambiguous"
        assert {c["name"] for c in data["candidates"]} == {"gmv", "revenue"}

    def test_unknown_term_returns_suggestions_and_empty_term_lists_all(self, subsystem):
        data = _run(LookupMetricTool(subsystem), {"term": "成交"})
        assert data["resolved"] is False and data["reason"] == "not_found"
        assert [m["name"] for m in data["suggestions"]] == ["gmv"]

        listing = _run(LookupMetricTool(subsystem), {})
        assert listing["count"] == 1 and listing["metrics"][0]["name"] == "gmv"

    def test_source_filter_hides_other_sources_metrics(self, subsystem):
        subsystem.semantic.save_metric(
            MetricDefinition(name="churn", display_name="", expression="COUNT(a)", source="crm")
        )
        data = _run(LookupMetricTool(subsystem), {"term": "churn", "source": "shop"})
        assert data["resolved"] is False and data["reason"] == "not_found"
        other = _run(LookupMetricTool(subsystem), {"term": "churn", "source": "crm"})
        assert other["resolved"] is True


class TestSaveVerifiedQuery:
    def test_promotes_successful_run_and_feeds_similarity_search(self, subsystem):
        result = subsystem.executor.execute("shop", "SELECT status, SUM(amount) FROM orders GROUP BY status")  # noqa: E501
        assert result.ok and result.run_id is not None

        data = _run(
            SaveVerifiedQueryTool(subsystem),
            {"question": "各状态订单金额", "run_id": result.run_id, "notes": "含退款"},
        )
        assert data["source"] == "shop" and data["sql"] == result.sql
        assert data["id"] == 1

        similar = subsystem.catalog.find_similar_queries("各状态订单金额", "shop")
        assert similar and similar[0]["id"] == 1
        assert similar[0]["checks"][0]["notes"] == "含退款"

        # search_catalog surfaces the same reuse hint when given the question.
        search = _run(
            SearchCatalogTool(subsystem), {"keyword": "orders", "question": "各状态订单金额"}
        )
        assert search["similar_queries"][0]["question"] == "各状态订单金额"

    def test_rejected_or_unknown_runs_cannot_be_verified(self, subsystem):
        rejected = subsystem.executor.execute("shop", "DELETE FROM orders")
        assert rejected.run_id is not None
        tool = SaveVerifiedQueryTool(subsystem)
        denied = asyncio.run(tool.execute({"question": "q", "run_id": rejected.run_id}))
        assert not denied.success and "only successful runs" in denied.error

        missing = asyncio.run(tool.execute({"question": "q", "run_id": 9999}))
        assert not missing.success
        bad = asyncio.run(tool.execute({"question": "q", "run_id": "abc"}))
        assert not bad.success
        assert subsystem.catalog.find_similar_queries("q") == []


class TestSearchKnowledge:
    def test_returns_passages_with_citation_ref(self, subsystem):
        data = _run(SearchKnowledgeTool(subsystem), {"query": "GMV 退款", "source": "shop"})
        assert data["hits"][0]["ref"] == "rules.md › 退款"
        assert "不含退款订单" in data["hits"][0]["text"]

    def test_no_hits_lists_known_document_sets(self, subsystem):
        data = _run(SearchKnowledgeTool(subsystem), {"query": "完全无关的内容xyz"})
        assert data["hits"] == [] and "shop" in data["hint"]


class TestCatalogDigestBudget:
    """摘要必须在工具侧收住体积：超限会被 render_result 头尾截断成非法 JSON。"""

    def test_digest_is_trimmed_and_omissions_are_reported(self):
        from dawu_agent.tools.builtin.db_tools import _trim_digests

        tables = [
            {
                "table": f"DATA_T{i:03d}",
                "comment": "业务表中文注释" * 6,
                "columns": [f"COL{j}_名称" for j in range(6)],
            }
            for i in range(40)
        ]
        trimmed, omitted = _trim_digests({"shop": tables}, budget=1000)
        assert 0 < len(trimmed["shop"]) < len(tables)
        assert omitted == {"shop": {"shown": len(trimmed["shop"]), "matched": len(tables)}}
        assert len(json.dumps(trimmed, ensure_ascii=False)) <= 1000

    def test_small_digest_is_returned_untouched(self):
        from dawu_agent.tools.builtin.db_tools import _trim_digests

        tables = [{"table": "orders", "comment": "订单", "columns": ["id", "amount"]}]
        trimmed, omitted = _trim_digests({"shop": tables}, budget=1000)
        assert trimmed == {"shop": tables}
        assert omitted == {}
