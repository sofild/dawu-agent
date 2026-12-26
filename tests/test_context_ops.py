"""Tests for context-shaping helpers (no domain tool names hard-coded)."""

import inspect
import json

from dawu_agent.core import context_ops
from dawu_agent.core.context_ops import (
    build_failed_actions_block,
    build_skill_priority_block,
    compress_session_history,
    detect_failed_actions,
    format_messages_for_dspy,
    inject_failed_actions_block,
)
from dawu_agent.llm.base import Message, ToolCall
from dawu_agent.tools.base import Tool
from dawu_agent.tools.registry import ToolRegistry


class _EchoTool(Tool):
    def __init__(self, name: str, description: str = "") -> None:
        self._name = name
        self._description = description

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def input_schema(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, arguments: dict) -> object:
        from dawu_agent.tools.base import ToolResult

        return ToolResult.ok({"ok": True})


def _history_with_failure(path: str = "a.txt") -> list[Message]:
    call = Message(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id="c1", name="file_write", arguments={"path": path})],
    )
    result = Message(
        role="tool", content="file_write does not accept parameter: path", tool_call_id="c1"
    )
    return [
        Message(role="system", content="SYS PROMPT"),
        Message(role="user", content="hi"),
        call,
        result,
    ]


class TestFailedActionsBlock:
    def test_block_is_prepended_to_first_system_message(self):
        msgs = inject_failed_actions_block(_history_with_failure())
        assert msgs[0].content.startswith("[DO-NOT-RETRY]")
        assert "file_write" in msgs[0].content
        assert msgs[0].content.endswith("SYS PROMPT")
        # input list is not mutated
        assert "DO-NOT-RETRY" not in _history_with_failure()[0].content

    def test_block_updates_when_new_failures_appear(self):
        # Regression: a second call must not early-return just because a
        # block already exists.
        msgs = inject_failed_actions_block(_history_with_failure("a.txt"))
        assert "a.txt" in msgs[0].content

        second = Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c2", name="file_write", arguments={"path": "b.txt"})],
        )
        second_result = Message(
            role="tool", content="Error: timeout", tool_call_id="c2"
        )
        msgs = inject_failed_actions_block([*msgs, second, second_result])
        assert msgs[0].content.count("[DO-NOT-RETRY]") == 1
        assert "b.txt" in msgs[0].content

    def test_block_is_removed_once_failures_are_gone(self):
        msgs = inject_failed_actions_block(_history_with_failure())
        cleaned = inject_failed_actions_block(
            [m for m in msgs if m.role == "system"] + [Message(role="user", content="new")]
        )
        assert cleaned[0].content == "SYS PROMPT"

    def test_unchanged_history_returns_same_list(self):
        msgs = [Message(role="system", content="SYS")]
        assert inject_failed_actions_block(msgs) is msgs

    def test_detect_aggregates_repeated_failures(self):
        history = _history_with_failure()
        history += [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c2", name="file_write", arguments={"path": "a.txt"})],
            ),
            Message(
                role="tool",
                content="file_write does not accept parameter: path",
                tool_call_id="c2",
            ),
        ]
        failed = detect_failed_actions(history)
        assert len(failed) == 1
        assert failed[0]["tool_name"] == "file_write"
        assert failed[0]["count"] == 2

    def test_block_capped_to_three_items_and_500_chars(self):
        failed = [{"tool_name": f"t{i}", "args": "x" * 200, "count": 1} for i in range(6)]
        block = build_failed_actions_block(failed)
        assert len(block) <= 501
        assert block.count("- t") == 3


class TestSkillPriorityBlock:
    def test_block_is_built_from_registry_triggers(self):
        registry = ToolRegistry()
        registry.register(_EchoTool("lookup_tool", "Lookup records by keyword"))
        registry.register_triggers("lookup_tool", ["record"])
        block = build_skill_priority_block(registry, "find a record")
        assert "lookup_tool" in block
        assert "SKILL-PRIORITY" in block

    def test_no_block_without_trigger_match(self):
        registry = ToolRegistry()
        registry.register(_EchoTool("lookup_tool", "Lookup records by keyword"))
        registry.register_triggers("lookup_tool", ["record"])
        assert build_skill_priority_block(registry, "weather today") == ""

    def test_no_domain_tool_names_hardcoded(self):
        source = inspect.getsource(context_ops)
        assert "query_school" not in source


class TestCompressSessionHistory:
    def test_digest_lists_tool_outcomes_and_keeps_anchors(self):
        history = _history_with_failure()
        history.append(Message(role="assistant", content="最终回答"))
        out = compress_session_history(history, "new input")
        roles = [m.role for m in out]
        assert roles[0] == "system"
        assert roles[1] == "user"
        digest = out[-1].content
        assert "试过 file_write" in digest
        assert "参数错误" in digest
        assert "最终回答" in digest
        assert "new input" not in digest

    def test_empty_history(self):
        assert compress_session_history([], "x") == []


class TestFormatForDspy:
    def test_non_ok_status_yields_candidate_hints(self):
        payload = {
            "_status": "no_match",
            "candidates": ["alpha", "beta"],
            "suggestion": "try alpha",
        }
        msgs = [
            Message(
                role="tool", content=json.dumps(payload, ensure_ascii=False), tool_call_id="c"
            ),
        ]
        text = format_messages_for_dspy(msgs)
        assert "[candidates]" in text
        assert "alpha" in text

    def test_ok_status_has_no_candidate_block(self):
        msgs = [Message(role="tool", content='{"_status": "ok", "data": []}', tool_call_id="c")]
        assert "[candidates]" not in format_messages_for_dspy(msgs)
