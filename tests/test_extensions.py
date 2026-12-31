"""P5 extensions: dialects, catalog snapshots, cross-source links/fusion, MCP server, embeddings."""

from __future__ import annotations

import asyncio
import json

import pytest

from dawu_agent.config.loader import ModelProfile
from dawu_agent.context.embeddings import (
    HASH_DIM,
    HashEmbeddingProvider,
    HttpEmbeddingProvider,
    cosine,
    provider_from_settings,
)
from dawu_agent.context.memory import MemoryManager
from dawu_agent.data.access import TablePolicy
from dawu_agent.data.dialects import DIALECT_REGISTRY, get_adapter
from dawu_agent.data.fusion import CrossSourceFusion, FusionSide
from dawu_agent.data.intent import AnalysisIntent, SourceContext
from dawu_agent.data.knowledge import KnowledgeBase
from dawu_agent.data.planner import QueryPlan, build_llm_context
from dawu_agent.tools.builtin.db_tools import CrossSourceQueryTool
from evals.golden import KNOWLEDGE_DIR
from tests.conftest import SOURCE
from tests.test_analyst import subsystem_for

ORDERS_SQL = "SELECT id, customer_id, amount FROM orders"
LEFT = FusionSide(source=SOURCE, sql=ORDERS_SQL, key="customer_id")
RIGHT = FusionSide(source=SOURCE, sql="SELECT id, name FROM customers", key="id")


def run(coro):
    return asyncio.run(coro)


class TestDialectRegistry:
    @pytest.mark.parametrize(
        ("dialect", "sample", "quoted"),
        [
            ("clickhouse", "SELECT * FROM `t` LIMIT 5", "`c`"),
            ("oracle", 'SELECT * FROM "t" FETCH FIRST 5 ROWS ONLY', '"c"'),
            ("mssql", "SELECT TOP 5 * FROM [t]", "[c]"),
        ],
    )
    def test_sql_builders(self, dialect, sample, quoted):
        adapter = get_adapter(dialect)
        assert isinstance(adapter, DIALECT_REGISTRY[dialect])
        assert adapter.sample_rows_sql("", "t", 5) == sample
        assert adapter.quote_ident("c") == quoted
        assert get_adapter("oracle+oracledb").name == "oracle"
        assert get_adapter("mssql+pyodbc").name == "mssql"
        assert get_adapter("clickhouse+native").name == "clickhouse"

    def test_system_schemas_are_stored_lowercase(self):
        from dawu_agent.data.dialects.generic import SYSTEM_SCHEMAS

        assert "system" in SYSTEM_SCHEMAS and "mdsys" in SYSTEM_SCHEMAS
        assert all(s == s.lower() for s in SYSTEM_SCHEMAS)


class TestCatalogSnapshots:
    def test_snapshot_rollback_restores_catalog_and_keeps_a_pre_rollback_copy(self, shop):
        before = len(shop.catalog.list_sources())
        snap = shop.catalog.snapshot("before-change")
        assert snap.exists() and "before-change" in snap.name
        shop.catalog.ensure_source("temp_source")
        assert len(shop.catalog.list_sources()) == before + 1
        shop.catalog.rollback(snap.name)
        assert len(shop.catalog.list_sources()) == before
        labels = [s["label"] for s in shop.catalog.list_snapshots()]
        assert "pre-rollback" in labels and "before-change" in labels
        with pytest.raises(FileNotFoundError):
            shop.catalog.rollback("does-not-exist.db")

    def test_list_snapshots_newest_first_with_label(self, shop):
        first = shop.catalog.snapshot("a")
        second = shop.catalog.snapshot("b")
        names = [s["name"] for s in shop.catalog.list_snapshots()]
        assert names.index(second.name) < names.index(first.name)
        assert all({"name", "label", "path", "size_bytes", "created_at"} <= set(s) for s in shop.catalog.list_snapshots())  # noqa: E501


class TestCrossSourceLinks:
    def test_add_and_list_links_either_side(self, shop):
        link_id = shop.catalog.add_cross_source_link(
            "crm", "users", ["id"], SOURCE, "customers", ["id"], note="customer master"
        )
        assert shop.catalog.add_cross_source_link(
            "crm", "users", ["id"], SOURCE, "customers", ["id"], note="updated"
        ) == link_id  # upsert, not duplicate
        links = shop.catalog.list_cross_source_links(SOURCE)
        assert len(links) == 1 and links[0]["columns_b"] == ["id"] and links[0]["note"] == "updated"
        assert shop.catalog.list_cross_source_links("crm")[0]["id"] == link_id
        assert shop.catalog.list_cross_source_links(status="confirmed") == links

    def test_confirmed_links_visible_in_source_context_and_llm_brief(self, shop):
        shop.catalog.add_cross_source_link(
            "crm", "users", ["id"], SOURCE, "customers", ["id"], note="customer master",
            status="confirmed",
        )
        shop.catalog.add_cross_source_link(
            "other", "x", ["id"], SOURCE, "orders", ["id"],
            note="unconfirmed-link", status="candidate",
        )
        ctx = SourceContext.load(shop.catalog, SOURCE)
        assert len(ctx.cross_source_links) == 1
        assert ctx.cross_source_links[0]["note"] == "customer master"
        plan = QueryPlan(
            question="q",
            source=SOURCE,
            intent=AnalysisIntent(question="q", source=SOURCE),
            sql=None,
        )
        brief = build_llm_context(plan, ctx, shop.semantic)
        assert "Confirmed cross-source links" in brief and "customer master" in brief
        assert "unconfirmed-link" not in brief


class TestFusion:
    def test_inner_join_prefixes_right_columns(self, shop):
        result = run(CrossSourceFusion(shop.executor).fuse(LEFT, RIGHT))
        assert result.ok
        assert (result.row_count, result.left_rows, result.right_rows) == (8, 8, 3)
        assert result.columns == ["id", "customer_id", "amount", "r_name"]
        assert result.rows[0]["r_name"] in {"Alice", "Bob", "Carol"}
        assert len(result.run_ids) == 2

    def test_missing_key_and_bad_join_are_reported(self, shop):
        fusion = CrossSourceFusion(shop.executor)
        missing = run(fusion.fuse(LEFT, FusionSide(SOURCE, "SELECT name FROM customers", "nope")))
        assert not missing.ok and "key column 'nope'" in missing.error
        bad = run(fusion.fuse(LEFT, RIGHT, how="cross"))
        assert not bad.ok and "unsupported join type" in bad.error

    def test_tool_fences_output_and_lists_links(self, shop):
        shop.catalog.add_cross_source_link(
            SOURCE, "orders", ["customer_id"], SOURCE, "customers", ["id"]
        )
        tool = CrossSourceQueryTool(subsystem_for(shop))
        outcome = run(
            tool.execute(
                {
                    "left_source": SOURCE,
                    "left_sql": LEFT.sql,
                    "left_key": "customer_id",
                    "right_source": SOURCE,
                    "right_sql": RIGHT.sql,
                    "right_key": "id",
                }
            )
        )
        assert outcome.success and outcome.data["row_count"] == 8
        assert outcome.data["preview"].startswith("<<<DATA") and outcome.data["links"]
        denied = run(tool.execute({"left_source": SOURCE}))
        assert not denied.success and "required" in denied.error


class TestMCPServer:
    def test_build_server_exposes_read_only_tools(self, shop):
        pytest.importorskip("mcp.server.fastmcp")
        from dawu_agent.server.mcp_server import EXPOSED, build_server

        server = build_server(subsystem_for(shop))
        tools = run(server.list_tools())
        assert sorted(tool.name for tool in tools) == sorted(EXPOSED)
        assert "run_readonly_sql" not in {tool.name for tool in tools}
        assert all(tool.description for tool in tools)
        describe = next(tool for tool in tools if tool.name == "catalog_describe_table")
        assert set(describe.inputSchema["required"]) == {"source", "table"}

    def test_mcp_call_round_trips_tool_result(self, shop):
        pytest.importorskip("mcp.server.fastmcp")
        from mcp.server.fastmcp.exceptions import ToolError

        from dawu_agent.server.mcp_server import build_server

        server = build_server(subsystem_for(shop))
        payload = json.loads(_text(run(server.call_tool("list_sources", {}))))
        assert payload["ok"] is True and payload["data"]["sources"][0]["name"] == SOURCE
        # Tool-level failures travel back as {"ok": false, "error": ...}.
        unknown = json.loads(
            _text(run(server.call_tool("catalog_describe_table", {"source": "nope", "table": "t"})))
        )
        assert unknown["ok"] is False and unknown["error"]
        # Missing required arguments are rejected by the MCP schema layer.
        with pytest.raises(ToolError, match="table"):
            run(server.call_tool("catalog_describe_table", {"source": SOURCE}))


def _text(content) -> str:
    """Extract text from FastMCP's unstructured (TextContent list) or structured output."""
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return content[0].text


class TestEmbeddings:
    def test_hash_provider_is_deterministic_and_normalized(self):
        provider = HashEmbeddingProvider()
        vector = provider.embed(["hello"])[0]
        assert len(vector) == HASH_DIM and vector == provider.embed(["hello"])[0]
        assert abs(sum(x * x for x in vector) - 1.0) < 1e-6

    def test_provider_selection(self):
        assert isinstance(provider_from_settings(None), HashEmbeddingProvider)
        profile = ModelProfile(api_key="k", base_url="https://gw.example/v1", timeout_seconds=7)
        http = provider_from_settings(profile, embedding_model="bge-m3")
        assert isinstance(http, HttpEmbeddingProvider) and http.model == "bge-m3"
        assert http.timeout == 7 and http.base_url == "https://gw.example/v1"

    def test_knowledge_semantic_blend_finds_paraphrases(self):
        class KeywordEmbedder:
            model = "keyword"

            def embed(self, texts):
                return [[1.0, 0.0] if "退款" in t or "退货" in t else [0.0, 1.0] for t in texts]

        plain = KnowledgeBase(KNOWLEDGE_DIR)
        assert plain.search("退货流程", SOURCE) == []  # no lexical overlap
        semantic = KnowledgeBase(KNOWLEDGE_DIR, embedder=KeywordEmbedder())
        hits = semantic.search("退货流程", SOURCE)
        assert hits and "refunded" in hits[0]["text"]
        assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0

    def test_memory_manager_uses_injected_provider(self, tmp_path):
        class Fixed:
            model = "fixed"

            def embed(self, texts):
                return [[0.5, 0.25] for _ in texts]

        manager = MemoryManager(persist_dir=tmp_path, embedder=Fixed())
        assert manager._compute_embedding("anything") == [0.5, 0.25]


def test_table_policy_default_is_open():
    assert TablePolicy().denied_targets == [] and TablePolicy().denies("s", "t") is False
