"""End-to-end 链路 B tests: the three question classes, replanning, delivery, tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dawu_agent.config.loader import DataSourceConfig
from dawu_agent.data.analyst import DataAnalyst
from dawu_agent.data.context import DataSubsystem
from dawu_agent.data.delivery import deliver, render_table, summarize
from dawu_agent.data.knowledge import KnowledgeBase
from dawu_agent.tools.builtin.db_tools import (
    DataCheckAvailabilityTool,
    DataPlanAndExecuteTool,
)
from evals.golden import KNOWLEDGE_DIR
from tests.conftest import SOURCE

STATUS_COUNTS = {"paid": 6, "refunded": 1, "pending": 1}
CUSTOMER_TOTALS = {"Alice": 537, "Carol": 537, "Bob": 478}
RANKING_QUESTION = "每位客户名称的订单金额总额"
CORRECT_JOIN_SQL = (
    "SELECT c.name, SUM(o.amount) AS total FROM orders o "
    "JOIN customers c ON c.id = o.customer_id GROUP BY c.name"
)


def run(coro):
    return asyncio.run(coro)


def analyst_for(shop, llm=None) -> DataAnalyst:
    knowledge = KnowledgeBase(KNOWLEDGE_DIR)
    return DataAnalyst(shop.catalog, shop.executor, shop.semantic, knowledge, llm)


def subsystem_for(shop, llm=None) -> DataSubsystem:
    return DataSubsystem(
        manager=shop.manager,
        catalog=shop.catalog,
        executor=shop.executor,
        semantic=shop.semantic,
        knowledge=KnowledgeBase(KNOWLEDGE_DIR),
        llm=llm,
    )


class ScriptedClient:
    """Fake LLM: call 1 returns intent JSON, later calls return ``sql``."""

    def __init__(self, intent: dict, sql: str) -> None:
        self.intent = intent
        self.sql = sql
        self.calls = 0
        self.sql_calls = 0  # SQL generations only

    async def chat(self, messages):
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(content=json.dumps(self.intent))
        self.sql_calls += 1
        return SimpleNamespace(content=f"```sql\n{self.sql}\n```")


def scripted(intent: dict, sql: str) -> ScriptedClient:
    return ScriptedClient(intent, sql)


RANKING_INTENT = {
    "intent": "ranking",
    "metrics": [{"term": "订单金额", "expression": "SUM(orders.amount)"}],
    "dimensions": ["customers.name"],
    "filters": [],
    "time_range": {},
    "limit": None,
    "output_format": "table",
}


class TestThreeQuestionClasses:
    def test_direct_answer_carries_convention_sql_and_lineage(self, shop):
        result = run(analyst_for(shop).answer("GMV 是多少？", SOURCE))
        assert result.status == "answered" and result.rows == [{"m0": 1094.0}]
        assert any(n.startswith("口径: gmv") for n in result.notes)
        assert "orders.status = 'paid'" in result.sql and result.tables == ["orders"]
        assert result.run["run_id"] and all(a["passed"] for a in result.assertions)
        assert result.knowledge[0]["ref"].startswith("metric_definitions.md")
        assert result.plan["origin"] == "rules"

    def test_derived_answer_passes_sum_consistency(self, shop):
        result = run(analyst_for(shop).answer("各订单状态分别有多少笔订单？", SOURCE))
        assert result.status == "answered"
        assert {r["status"]: r["m0"] for r in result.rows} == STATUS_COUNTS
        assert any(a["kind"] == "sum_consistency" and a["passed"] for a in result.assertions)
        assert any("未在语义层定义" in n for n in result.notes)

    def test_unsatisfiable_registers_gap_and_runs_nothing(self, shop):
        before = len(shop.catalog.list_query_runs(SOURCE))
        result = run(analyst_for(shop).answer("各获客渠道（channel）的订单数是多少？", SOURCE))
        assert result.status == "unsatisfiable" and result.rows is None and result.sql is None
        assert "无法回答" in result.explain() and "获客渠道" in result.explain()
        gaps = shop.catalog.list_data_gaps(SOURCE)
        assert gaps and result.gap_id == gaps[-1]["id"] and "获客渠道" in gaps[-1]["missing"]
        again = run(analyst_for(shop).answer("各获客渠道的订单数", SOURCE, register_gap=False))
        assert again.status == "unsatisfiable" and again.gap_id is None
        assert len(shop.catalog.list_query_runs(SOURCE)) == before

    def test_blocked_until_relationship_confirmed(self, shop):
        rels = shop.catalog.list_relationships(source_name=SOURCE)
        for rel in rels:
            shop.catalog.set_relationship_status(rel["id"], "candidate")
        try:
            result = run(analyst_for(shop).answer(RANKING_QUESTION, SOURCE))
        finally:
            for rel in rels:
                shop.catalog.set_relationship_status(rel["id"], "confirmed", "test")
        assert result.status == "blocked" and result.rows is None
        assert "catalog confirm" in result.explain()

    def test_needs_source_when_ambiguous_or_unknown(self, shop):
        assert run(analyst_for(shop).answer("GMV", "nope")).status == "needs_source"
        shop.manager.add_source(DataSourceConfig(name="crm", url="sqlite:///crm.db"))
        shop.catalog.ensure_source("crm")
        assert run(analyst_for(shop).answer("GMV 是多少？", "")).status == "needs_source"
        assert run(analyst_for(shop).answer("GMV 是多少？", SOURCE)).status == "answered"


class TestReplanning:
    @pytest.fixture()
    def wrong_join(self, shop):
        """Confirm a fan-out relationship (orders.status -> customers.city) and hide the real FK."""
        real = next(
            r
            for r in shop.catalog.list_relationships(source_name=SOURCE)
            if {r["src_table"], r["dst_table"]} == {"orders", "customers"}
        )
        shop.catalog.set_relationship_status(real["id"], "candidate")
        # upsert keeps an existing row's status, so confirm explicitly (the row
        # may have been left "rejected" by a previous test's teardown).
        wrong_id = shop.catalog.upsert_relationship(
            shop.catalog.get_source_id(SOURCE),
            ("", "orders", ["status"]),
            ("", "customers", ["city"]),
            "n:1",
            1.0,
            [{"kind": "test"}],
        )
        shop.catalog.set_relationship_status(wrong_id, "confirmed", "test")
        yield wrong_id
        shop.catalog.set_relationship_status(wrong_id, "rejected", "test")
        shop.catalog.set_relationship_status(real["id"], "confirmed", "test")

    def test_without_llm_a_failed_assertion_is_reported_not_hidden(self, shop, wrong_join):
        result = run(analyst_for(shop).answer(RANKING_QUESTION, SOURCE))
        assert result.status == "failed" and result.rows == []
        assert "扇出" in result.explain()
        assert result.attempts[-1]["assertions_failed"][0] == "grain_no_fanout"

    def test_with_llm_the_analyst_replans_once_and_succeeds(self, shop, wrong_join):
        client = scripted(RANKING_INTENT, CORRECT_JOIN_SQL)
        result = run(analyst_for(shop, client).answer(RANKING_QUESTION, SOURCE))
        assert result.status == "answered" and client.sql_calls == 1
        assert [a["origin"] for a in result.attempts] == ["rules", "llm"]
        assert result.intent["parse_method"] == "llm"
        assert {r["name"]: r["total"] for r in result.rows} == CUSTOMER_TOTALS

    def test_llm_errors_are_bounded_by_max_replans(self, shop):
        trend = {
            "intent": "trend",
            "metrics": [{"term": "订单金额", "expression": "SUM(orders.amount)"}],
            "time_range": {"grain": "month", "column": "orders.created_at"},
        }
        client = scripted(trend, "SELECT * FROM missing_table")
        analyst = analyst_for(shop, client)
        analyst.max_replans = 1
        result = run(analyst.answer("每月订单金额总额趋势", SOURCE))
        assert result.status == "failed" and client.sql_calls == 2
        assert all(a["origin"] == "llm" and not a["ok"] for a in result.attempts)
        assert "执行失败" in result.explain()


class TestNeedsLLM:
    def test_returns_brief_then_accepts_agent_sql(self, shop):
        analyst = analyst_for(shop)
        brief = run(analyst.answer("每月订单金额总额趋势", SOURCE))
        assert brief.status == "needs_llm" and "orders.created_at" in brief.llm_brief
        assert "Dialect: sqlite" in brief.llm_brief and brief.rows is None
        sql = (
            "SELECT substr(created_at, 1, 7) AS month, SUM(amount) AS total "
            "FROM orders GROUP BY month ORDER BY month"
        )
        result = run(analyst.answer("每月订单金额总额趋势", SOURCE, sql=sql))
        assert result.status == "answered" and result.plan["origin"] == "agent"
        assert [r["month"] for r in result.rows] == ["2026-01", "2026-02"]
        assert [r["total"] for r in result.rows] == [596, 956]  # all statuses, no 口径 filter

    def test_agent_sql_is_still_guarded(self, shop):
        result = run(analyst_for(shop).answer("GMV", SOURCE, sql="DELETE FROM orders"))
        assert result.status == "failed" and "only SELECT" in result.attempts[-1]["error"]


class TestDelivery:
    def test_table_summary_and_footnote(self, shop):
        result = run(analyst_for(shop).answer("各订单状态分别有多少笔订单？", SOURCE))
        delivery = deliver(result, "table", results_dir=shop.executor.results_dir)
        assert delivery.text.startswith("共 3 组，m0 合计 8")
        assert "status | m0" in delivery.text and "paid | 6" in delivery.text
        status_sql = (
            "SQL: SELECT orders.status AS status, COUNT(*) AS m0 "
            "FROM orders GROUP BY orders.status"
        )
        assert status_sql in delivery.footnote
        assert "来源表: orders (数据源 eval_shop)" in delivery.footnote
        assert summarize(result).endswith("paid（6）。")
        assert render_table([]) == "(no rows)"

    def test_files_are_written_with_lineage(self, shop, tmp_path):
        gmv = run(analyst_for(shop).answer("GMV 是多少？", SOURCE))
        csv = deliver(gmv, "csv", results_dir=tmp_path)
        assert csv.files and csv.files[0].endswith(".csv")
        assert Path(csv.files[0]).read_text(encoding="utf-8-sig").splitlines()[0] == "m0"
        json_out = deliver(gmv, "json", results_dir=tmp_path, snapshot_at="2026-02-26T00:00:00Z")
        payload = json.loads(Path(json_out.files[-1]).read_text(encoding="utf-8"))
        assert payload["rows"] == [{"m0": 1094.0}] and "口径: gmv" in payload["footnote"]
        assert "快照 2026-02-26T00:00:00Z" in json_out.footnote
        summary = deliver(gmv, "summary", results_dir=tmp_path)
        assert summary.text.startswith("m0 = 1094.0") and summary.files == []

    def test_chart_and_report_use_the_data_file(self, shop, tmp_path):
        result = run(analyst_for(shop).answer("各订单状态分别有多少笔订单？", SOURCE))
        chart = deliver(result, "chart", results_dir=tmp_path)
        assert chart.chart == {
            "type": "bar",
            "x": "status",
            "y": "m0",
            "title": result.question,
            "data_file": chart.files[0],
        }
        assert chart.chart["data_file"].endswith(".csv") and Path(chart.chart["data_file"]).exists()
        report = deliver(result, "report", results_dir=tmp_path)
        assert report.text.startswith(f"# {result.question}")
        assert "## 口径与数据来源" in report.text
        assert len(report.files) == 1 and report.files[0].endswith(".csv")

    def test_non_answered_results_explain_themselves(self, shop, tmp_path):
        result = run(analyst_for(shop).answer("各获客渠道（channel）的订单数是多少？", SOURCE))
        delivery = deliver(result, "csv", results_dir=tmp_path)
        assert delivery.files == [] and "无法回答" in delivery.text


class TestTools:
    def test_check_availability_executes_nothing(self, shop):
        before = len(shop.catalog.list_query_runs(SOURCE))
        tool = DataCheckAvailabilityTool(subsystem_for(shop))
        outcome = run(tool.execute({"question": "各城市 GMV", "source": SOURCE}))
        assert outcome.success and outcome.data["status"] == "direct"
        assert outcome.data["intent"]["dimensions"] == ["customers.city"]
        assert "warning" not in outcome.data
        assert len(shop.catalog.list_query_runs(SOURCE)) == before

    def test_plan_and_execute_returns_text_rows_and_run_id(self, shop):
        tool = DataPlanAndExecuteTool(subsystem_for(shop))
        outcome = run(tool.execute({"question": "GMV 是多少？", "source": SOURCE}))
        assert outcome.success
        data = outcome.data
        assert data["status"] == "answered" and data["rows"] == [{"m0": 1094.0}]
        assert "m0 = 1094.0" in data["text"] and "口径: gmv" in data["text"]
        assert data["run"]["run_id"] and "save_verified_query" in data["hint"]
        assert "快照" in data["footnote"]
        blocked = run(tool.execute({"question": "各获客渠道的订单数", "source": SOURCE}))
        assert blocked.data["status"] == "unsatisfiable" and "无法回答" in blocked.data["text"]
