"""Tests for intent parsing, availability checks and query planning (链路 B P1/P3/P4)."""

from __future__ import annotations

import asyncio
from datetime import date
from types import SimpleNamespace

from dawu_agent.data.availability import check_availability
from dawu_agent.data.intent import (
    AnalysisIntent,
    SourceContext,
    intent_from_llm_json,
    parse_intent,
    parse_intent_with_llm,
)
from dawu_agent.data.planner import build_llm_context, compile_sql, extract_sql, plan_query
from dawu_agent.data.semantic_store import SemanticStore
from tests.conftest import SOURCE

TODAY = date(2026, 2, 26)


def ask(shop, question: str, ctx: SourceContext | None = None) -> AnalysisIntent:
    return parse_intent(question, SOURCE, shop.semantic, ctx or shop.ctx, TODAY)


class TestRuleIntent:
    def test_group_count_resolves_dimension_through_comment(self, shop):
        intent = ask(shop, "各订单状态分别有多少笔订单？")
        assert intent.intent == "aggregate"
        assert intent.metrics[0].expression == "COUNT(*)"
        assert intent.dimensions == ["orders.status"]
        assert intent.base_table == "orders"
        assert intent.ambiguities == []

    def test_time_range_is_half_open_and_output_format_detected(self, shop):
        intent = ask(shop, "2026年1月订单金额合计，画成柱状图")
        assert (intent.time_range.start, intent.time_range.end) == ("2026-01-01", "2026-02-01")
        assert intent.time_range.column == "orders.created_at"
        assert intent.metrics[0].aggregate == "SUM"
        assert intent.output_format == "chart"
        assert intent.intent == "aggregate"

    def test_semantic_metric_brings_its_filters_and_ranking_limit(self, shop):
        intent = ask(shop, "GMV 前3名客户")
        assert intent.metrics[0].name == "gmv"
        assert intent.filters[0].column == "orders.status" and intent.filters[0].value == "paid"
        assert intent.limit == 3 and intent.intent == "ranking"

    def test_relative_time_expressions(self, shop):
        last_month = ask(shop, "上月订单数")
        assert (last_month.time_range.start, last_month.time_range.end) == (
            "2026-01-01",
            "2026-02-01",
        )
        recent = ask(shop, "最近7天每天订单数")
        assert recent.time_range.start == "2026-02-19" and recent.time_range.end == "2026-02-26"
        assert recent.time_range.grain == "day" and recent.intent == "trend"

    def test_unknown_grouping_concept_is_reported_not_guessed(self, shop):
        intent = ask(shop, "各获客渠道（channel）的订单数是多少？")
        assert intent.metrics[0].expression == "COUNT(*)"
        assert any(a.startswith("未找到字段: 获客渠道") for a in intent.ambiguities)

    def test_unsurveyed_source_warns(self, tmp_path):
        ctx = SourceContext("fresh", {}, [])
        intent = parse_intent("订单数", "fresh", SemanticStore(tmp_path / "s"), ctx, TODAY)
        assert intent.warnings and "survey" in intent.warnings[0]


class TestLLMIntent:
    def test_valid_json_is_accepted_and_catalog_checked(self, shop):
        data = {
            "intent": "aggregate",
            "metrics": [
                {"term": "订单金额", "expression": "SUM(orders.amount)", "aggregate": "SUM"}
            ],
            "dimensions": ["customers.city"],
            "time_range": {
                "start": "2026-01-01",
                "end": "2026-02-01",
                "grain": "",
                "column": "orders.created_at",
            },
            "filters": [{"column": "orders.status", "op": "=", "value": "paid"}],
            "limit": None,
            "output_format": "table",
            "ambiguities": [],
        }
        intent = intent_from_llm_json(
            data, "1月各城市已支付订单金额", SOURCE, shop.ctx, shop.semantic
        )
        assert intent.parse_method == "llm"
        assert intent.dimensions == ["customers.city"] and intent.filters[0].resolved
        assert intent.time_range.column == "orders.created_at"

    def test_hallucinated_columns_and_metrics_become_ambiguities(self, shop):
        data = {
            "metrics": [{"name": "nope"}, {"expression": "SUM(orders.gross)"}],
            "dimensions": ["orders.channel"],
            "filters": [{"column": "orders.channel", "value": "x"}],
        }
        intent = intent_from_llm_json(data, "x", SOURCE, shop.ctx, shop.semantic)
        assert intent.metrics == [] and intent.dimensions == [] and intent.filters == []
        joined = " ".join(intent.ambiguities)
        assert "nope" in joined and "orders.gross" in joined and "orders.channel" in joined

    def test_unresolved_metric_name_with_expression_is_validated_not_rejected(self, shop):
        # "order_count" is not a registered metric, but COUNT(*) is a valid
        # expression: it is a coined label, not a hallucinated definition.
        data = {"metrics": [{"term": "订单数", "name": "order_count", "expression": "COUNT(*)"}]}
        intent = intent_from_llm_json(data, "各状态订单数", SOURCE, shop.ctx, shop.semantic)
        assert intent.ambiguities == []
        assert intent.metrics[0].expression == "COUNT(*)" and intent.metrics[0].resolved

    def test_llm_parser_falls_back_to_rules_on_bad_json(self, shop):
        class Client:
            async def chat(self, messages):
                return SimpleNamespace(content="not json at all")

        intent = asyncio.run(
            parse_intent_with_llm("GMV", SOURCE, Client(), shop.semantic, shop.ctx, TODAY)
        )
        assert intent.parse_method == "rules" and intent.metrics[0].name == "gmv"
        assert any("回退" in w for w in intent.warnings)


class TestAvailability:
    def test_direct_when_metric_defined_and_fields_exist(self, shop):
        report = check_availability(ask(shop, "各城市 GMV"), shop.ctx, shop.semantic)
        assert report.status == "direct", report.to_dict()
        assert report.required_tables == ["customers", "orders"]

    def test_derived_when_measure_is_not_a_defined_metric(self, shop):
        report = check_availability(
            ask(shop, "各订单状态分别有多少笔订单？"), shop.ctx, shop.semantic
        )
        assert report.status == "derivable"
        assert report.derived_metrics[0]["expression"] == "COUNT(*)"

    def test_unsatisfiable_when_grouping_field_does_not_exist(self, shop):
        report = check_availability(
            ask(shop, "各获客渠道（channel）的订单数"), shop.ctx, shop.semantic
        )
        assert report.status == "unsatisfiable"
        assert any("获客渠道" in m for m in report.missing)

    def test_blocked_until_candidate_relationship_is_confirmed(self, shop):
        candidates = [dict(r, status="candidate") for r in shop.ctx.relationships]
        unconfirmed = SourceContext(SOURCE, shop.ctx.tables, [], candidates)
        intent = ask(shop, "各客户名称的订单金额总额", unconfirmed)
        report = check_availability(intent, unconfirmed, shop.semantic)
        assert report.status == "blocked"
        assert any("catalog confirm" in a for a in report.actions)

    def test_blocked_when_source_not_surveyed(self):
        intent = AnalysisIntent(question="2025年订单", source="fresh")
        report = check_availability(intent, SourceContext("fresh", {}, []))
        assert report.status == "blocked" and "survey_datasource" in report.actions[0]

    def test_time_coverage_warning(self, shop):
        report = check_availability(ask(shop, "2025年订单金额合计"), shop.ctx, shop.semantic)
        assert any("超出数据覆盖" in w for w in report.warnings)


class TestPlanner:
    def test_compiles_defined_metric_with_its_filters(self, shop):
        plan = plan_query(ask(shop, "GMV"), shop.ctx, shop.catalog)
        assert plan.origin in {"rules", "verified"} and plan.sql
        result = shop.executor.execute(SOURCE, plan.sql)
        assert result.ok and result.rows == [{"m0": 1094.0}]

    def test_compiles_join_with_confirmed_relationship_and_asserts_no_fanout(self, shop):
        plan = plan_query(ask(shop, "每位客户名称的订单金额总额，从高到低"), shop.ctx, shop.catalog)
        assert plan.sql and plan.joins and plan.joins[0].right == "customers"
        assert "JOIN customers ON orders.customer_id = customers.id" in plan.sql
        assert any(a["kind"] == "grain_no_fanout" for a in plan.assertions)
        result = shop.executor.execute(SOURCE, plan.sql)
        # Refunded orders are included because no 口径 filter was named.
        assert {r["name"]: r["m0"] for r in result.rows} == {
            "Alice": 537.0,
            "Carol": 537.0,
            "Bob": 478.0,
        }
        assert result.rows[0]["m0"] == 537.0 and result.rows[-1]["m0"] == 478.0

    def test_verified_query_is_reused_when_question_matches(self, shop):
        question = "各商品类目分别有多少笔订单？"
        shop.catalog.add_verified_query(
            question=question,
            sql="SELECT p.category, COUNT(*) FROM orders o JOIN products p ON p.id = o.product_id GROUP BY p.category",  # noqa: E501
            source_name=SOURCE,
            dialect="sqlite",
        )
        plan = plan_query(ask(shop, question), shop.ctx, shop.catalog)
        assert plan.origin == "verified" and plan.reused_query_id == 1
        assert "p.category" in plan.sql

    def test_needs_llm_for_grain_truncation_and_builds_constrained_context(self, shop):
        intent = ask(shop, "每月订单金额总额趋势")
        assert intent.time_range.grain == "month"
        plan = plan_query(intent, shop.ctx, shop.catalog)
        assert plan.needs_llm and plan.fallback == "report"
        context = build_llm_context(
            plan, shop.ctx, shop.semantic, dialect="sqlite", knowledge_text="口径: 金额=paid"
        )
        assert "orders.created_at" in context and "confirmed relationships" in context.lower()
        assert "口径: 金额=paid" in context and "Dialect: sqlite" in context

    def test_extract_sql_from_model_reply(self):
        assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
        assert extract_sql("Here:\nSELECT a FROM t WHERE x = 1") == "SELECT a FROM t WHERE x = 1"
        assert extract_sql("no sql here") is None

    def test_compile_rejects_unreachable_table(self, shop):
        ctx = SourceContext(SOURCE, shop.ctx.tables, [], [])
        sql, _joins, notes = compile_sql(ask(shop, "每位客户名称的订单金额总额", ctx), ctx)
        assert sql is None and any("已确认关系" in n for n in notes)
