"""Tests for ToolRegistry ordering (prompt-cache stability) and result rendering."""

from dawu_agent.tools.base import Tool, ToolResult
from dawu_agent.tools.registry import ToolRegistry


class _StubTool(Tool):
    def __init__(self, name: str, description: str = "", data: object = "") -> None:
        self._name = name
        self._description = description
        self._data = data

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def input_schema(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, arguments: dict) -> ToolResult:
        return ToolResult.ok(self._data)


class TestRegistryOrdering:
    async def test_tool_order_is_registration_order_and_ignores_usage(self):
        reg = ToolRegistry()
        for name in ("alpha", "bravo", "charlie", "delta"):
            reg.register(_StubTool(name), core=True)

        before = [t["function"]["name"] for t in reg.get_for_llm(limit=10)]
        assert before == ["alpha", "bravo", "charlie", "delta"]

        # Heavy usage of one tool must not reorder the list: a stable tool
        # block keeps the serialized prompt prefix cache-friendly.
        for _ in range(5):
            await reg.execute("delta", {})
        after = [t["function"]["name"] for t in reg.get_for_llm(limit=10)]
        assert after == before

    async def test_limit_keeps_first_registered(self):
        reg = ToolRegistry()
        for name in ("a", "b", "c", "d"):
            reg.register(_StubTool(name), core=True)
        assert [t["function"]["name"] for t in reg.get_for_llm(limit=2)] == ["a", "b"]

    def test_web_search_suppressed_when_skill_trigger_matches(self):
        reg = ToolRegistry()
        reg.register(_StubTool("bing_search", "web search"), core=True)
        reg.register(_StubTool("lookup", "lookup records"))
        reg.register_triggers("lookup", ["record"])

        names = [t["function"]["name"] for t in reg.get_for_llm(context_hint="find a record")]
        assert "lookup" in names
        assert "bing_search" not in names
        event = reg.consume_last_web_search_suppression()
        assert event is not None
        assert event["suppressed_tools"] == ["bing_search"]
        # consume semantics: second read returns None
        assert reg.consume_last_web_search_suppression() is None

    def test_web_search_kept_without_skill_match(self):
        reg = ToolRegistry()
        reg.register(_StubTool("bing_search", "web search"), core=True)
        reg.register(_StubTool("lookup", "lookup records"))
        reg.register_triggers("lookup", ["record"])
        names = [t["function"]["name"] for t in reg.get_for_llm(context_hint="weather today")]
        assert "bing_search" in names
        assert reg.consume_last_web_search_suppression() is None


class TestResultRendering:
    async def test_long_string_results_are_truncated_in_place(self):
        reg = ToolRegistry(max_result_chars=100)
        reg.register(_StubTool("big", data="x" * 1000))
        result = await reg.execute("big", {})
        assert result.truncated is True
        assert len(result.data) <= 100 + 60
        assert "Omitted" in result.data

    async def test_structured_results_keep_type_but_render_slimmed(self):
        reg = ToolRegistry(max_result_chars=200)
        payload = {"rows": [{"id": i, "name": "n" * 20} for i in range(50)]}
        reg.register(_StubTool("struct", data=payload))
        result = await reg.execute("struct", {})
        assert isinstance(result.data, dict)  # type preserved for callers

        text = reg.render_result(result)
        assert len(text) <= 200 + 60
        assert text.startswith("{")  # JSON, never Python repr
        import json as _json

        parsed = _json.loads(text)
        # P2-2: oversized dicts are slimmed field-by-field so JSON stays parseable.
        assert len(parsed["rows"]) < 50

    def test_render_error_only_result(self):
        text = ToolRegistry().render_result(ToolResult.error("boom"))
        assert text == "boom"

    def test_oversized_dict_is_slimmed_field_by_field_keeping_metadata(self):
        reg = ToolRegistry(max_result_chars=800)
        payload = {
            "source": "shop",
            "row_count": 42,
            "run_id": "r-1",
            "csv_path": "runs/r-1.csv",
            "preview": " | ".join(f"row{i}" for i in range(2000)),
            "summary": "s" * 1500,
            "rows": [{"k": "v" * 50} for _ in range(100)],
        }
        result = ToolResult.ok(payload)
        text = reg.render_result(result)
        # Still valid JSON and keeps scalar metadata intact (no head+tail cutting).
        import json as _json

        parsed = _json.loads(text)
        assert parsed["row_count"] == 42
        assert parsed["run_id"] == "r-1"
        assert parsed["csv_path"] == "runs/r-1.csv"
        assert len(parsed["preview"]) < 2000
        assert len(text) <= 800 + 60
