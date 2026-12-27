"""Main-loop guards: empty-reply retry and the two one-shot final-answer guards.

A lightweight harness drives ``Agent.run_stream`` with a scripted LLM and a
fake tool, without ``Agent.initialize()`` (which would pull in vector memory).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dawu_agent.config.loader import Settings
from dawu_agent.core.agent import Agent
from dawu_agent.core.budget import Budget, BudgetConfig
from dawu_agent.core.events import (
    ErrorEvent,
    FinalResponseEvent,
    PermissionRequestEvent,
    ToolResultEvent,
)
from dawu_agent.core.session import SessionEventLog
from dawu_agent.core.state import AgentState
from dawu_agent.core.verifier import DefaultVerifierCheck, Verifier
from dawu_agent.llm.base import StreamChunk, ToolCall
from dawu_agent.observability.telemetry import TelemetryManager
from dawu_agent.security.permissions import Action
from dawu_agent.tools.base import ConcurrencyMode, Tool, ToolCategory, ToolResult

TOOL = "fake_lookup"
TRIGGER = "查询"
QUERY = f"请{TRIGGER}订单总额"


@dataclass
class Step:
    """One scripted LLM reply: optional tool call, optional text, finish reason."""

    text: str = ""
    tool: dict[str, Any] | None = None
    finish: str | None = "stop"


def tool_step() -> Step:
    return Step(tool={"q": 1}, finish="tool_calls")


class ScriptedLLM:
    """Replays one Step per ``chat_stream`` call."""

    def __init__(self, steps: list[Step]) -> None:
        self.steps = list(steps)
        self.calls = 0

    def count_tokens(self, messages: Any) -> int:
        return sum(len(str(getattr(m, "content", "") or "")) for m in messages) // 4 + 1

    async def chat_stream(self, messages: Any, tools: Any = None, **kwargs: Any):
        self.calls += 1
        step = self.steps.pop(0)
        if step.tool:
            yield StreamChunk(
                tool_call=ToolCall(id=f"call-{self.calls}", name=TOOL, arguments=step.tool)
            )
        if step.text:
            yield StreamChunk(content=step.text)
        yield StreamChunk(finish_reason=step.finish)


class FakeTool(Tool):
    def __init__(self, succeed: bool) -> None:
        self._succeed = succeed
        self.calls = 0

    @property
    def name(self) -> str:
        return TOOL

    @property
    def description(self) -> str:
        return "Fake lookup used by the loop-guard tests."

    @property
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"q": {"type": "integer"}}}

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.DATA

    @property
    def concurrency_mode(self) -> ConcurrencyMode:
        return ConcurrencyMode.READ_ONLY

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.calls += 1
        if self._succeed:
            return ToolResult.ok({"rows": [1]})
        return ToolResult.error("boom")


def make_agent(steps: list[Step], *, tool_succeeds: bool = True) -> tuple[Agent, ScriptedLLM]:
    settings = Settings()
    telemetry = TelemetryManager(settings)
    telemetry.initialize()
    agent = Agent(settings=settings, telemetry=telemetry)
    agent._state.max_turns = 10
    llm = ScriptedLLM(steps)
    agent._llm_client = llm
    agent._primary_llm_client = llm
    agent._session_log = SessionEventLog()
    agent._budget = Budget(BudgetConfig(max_turns=10))
    agent._verifier = Verifier()
    agent._verifier.register_check(DefaultVerifierCheck())
    agent._tool_registry.register(FakeTool(tool_succeeds))
    agent._tool_registry.register_triggers(TOOL, [TRIGGER])
    agent._initialized = True
    return agent, llm


async def run(agent: Agent, question: str) -> list[Any]:
    return [event async for event in agent.run_stream(question)]


def final_text(events: list[Any]) -> str:
    return next(e.text for e in events if isinstance(e, FinalResponseEvent))


def error_types(events: list[Any]) -> list[str]:
    return [e.error_type for e in events if isinstance(e, ErrorEvent)]


class TestEmptyReply:
    async def test_empty_stop_reply_is_retried_then_answered(self):
        agent, llm = make_agent([Step(""), Step("答案")])
        events = await run(agent, "你好")
        assert final_text(events) == "答案"
        assert error_types(events) == ["empty_response"]
        assert llm.calls == 2

    async def test_three_empty_replies_terminate_with_a_message(self):
        # The 4th empty reply is the one that sees consecutive_errors == 3.
        agent, llm = make_agent([Step("")] * 4)
        events = await run(agent, "你好")
        assert "空回复" in final_text(events)
        assert agent._state.status == AgentState.ERROR
        assert llm.calls == 4

    async def test_tool_call_finish_without_parsed_calls_is_retried(self):
        agent, _ = make_agent([Step(finish="tool_calls"), Step("答案")])
        events = await run(agent, "你好")
        assert final_text(events) == "答案"
        assert error_types(events) == ["empty_response"]


class TestZeroToolGuard:
    async def test_nudges_once_when_triggers_match(self):
        agent, llm = make_agent([Step("直接回答"), tool_step(), Step("基于数据的回答")])
        events = await run(agent, QUERY)
        assert final_text(events) == "基于数据的回答"
        assert llm.calls == 3
        assert error_types(events) == ["zero_tool_answer"]

    async def test_accepts_direct_answer_when_no_trigger_matches(self):
        agent, llm = make_agent([Step("你好！")])
        events = await run(agent, "你好")
        assert final_text(events) == "你好！"
        assert llm.calls == 1 and error_types(events) == []

    async def test_guard_is_one_shot(self):
        agent, llm = make_agent([Step("A"), Step("B")])
        events = await run(agent, QUERY)
        assert final_text(events) == "B"
        assert llm.calls == 2
        assert error_types(events) == ["zero_tool_answer"]


class TestFailedToolsGuard:
    async def test_nudges_once_after_all_tools_failed(self):
        agent, llm = make_agent(
            [tool_step(), Step("大约 100"), Step("无法获取数据")], tool_succeeds=False
        )
        events = await run(agent, QUERY)
        assert final_text(events) == "无法获取数据"
        assert llm.calls == 3
        assert error_types(events) == ["failed_tools_answer"]

    async def test_permission_denies_do_not_count_as_failures(self):
        agent, llm = make_agent([tool_step(), Step("权限被拒绝，无法查询")])
        agent._permission_manager.add_rule(TOOL, Action.DENY)
        events = await run(agent, QUERY)
        assert final_text(events) == "权限被拒绝，无法查询"
        assert llm.calls == 2
        assert "failed_tools_answer" not in error_types(events)

    async def test_successful_tool_turn_does_not_nudge(self):
        agent, llm = make_agent([tool_step(), Step("结果如下")])
        events = await run(agent, QUERY)
        assert final_text(events) == "结果如下"
        assert llm.calls == 2
        assert error_types(events) == []


class TestSessionPermissions:
    async def test_always_allow_skips_subsequent_prompts_for_same_tool(self):
        agent, _ = make_agent([tool_step(), tool_step(), Step("完成")])
        agent._permission_manager.add_rule(TOOL, Action.ASK)
        agent.set_permission_responder(None, timeout_seconds=5)
        events: list[Any] = []
        async for event in agent.run_stream(QUERY):
            events.append(event)
            if isinstance(event, PermissionRequestEvent):
                assert agent.respond_permission(
                    True, tool_use_id=event.tool_use_id, always_allow=True
                )
        requests = [e for e in events if isinstance(e, PermissionRequestEvent)]
        assert len(requests) == 1
        results = [e for e in events if isinstance(e, ToolResultEvent)]
        assert len(results) == 2
        assert not any(result.is_error for result in results)
        assert final_text(events) == "完成"

    def test_session_allow_does_not_override_deny(self):
        agent, _ = make_agent([])
        agent._permission_manager.add_rule(TOOL, Action.ASK)
        agent._session_allowed_tools.add(TOOL)
        tc = ToolCall(id="call-1", name=TOOL, arguments={})
        assert agent._check_tool_permission(tc).action == Action.ALLOW
        agent._permission_manager.add_rule(TOOL, Action.DENY)
        assert agent._check_tool_permission(tc).action == Action.DENY


class TestGuardLifecycle:
    async def test_rearmed_for_a_new_session(self):
        agent, _ = make_agent([Step("A"), Step("B"), Step("C"), Step("D")])
        first = await run(agent, QUERY)
        assert error_types(first) == ["zero_tool_answer"]
        second = await run(agent, QUERY)
        assert error_types(second) == ["zero_tool_answer"]

    async def test_rearmed_on_continuation(self):
        agent, _ = make_agent([Step("A"), Step("B"), Step("C")])
        await run(agent, QUERY)
        agent._state.zero_tool_nudge_done = True
        agent._state.failed_tools_nudge_done = True
        events = [e async for e in agent.run_stream("继续", continue_session=True)]
        assert final_text(events) == "C"
        assert agent._state.zero_tool_nudge_done is False
        assert agent._state.failed_tools_nudge_done is False


def test_tool_result_ok_carries_no_error_so_the_verifier_passes():
    # Regression: the `error` classmethod used to leak into the dataclass
    # default, so every successful result failed DefaultVerifierCheck.
    result = ToolResult.ok({"rows": [1]})
    assert result.error is None
    assert DefaultVerifierCheck().check(TOOL, {}, result).passed


class TestPerMessageTurnLimit:
    async def test_turn_limit_does_not_accumulate_across_user_messages(self):
        # 同一次会话里的多轮用户输入，共享同一段对话历史，但轮次上限按单次输入重置。
        agent, llm = make_agent([tool_step(), Step("第一轮"), tool_step(), Step("第二轮")])
        agent.settings.agent.max_turns = 2
        agent._state.max_turns = 2
        agent._budget = agent._build_budget()

        first = await run(agent, QUERY)
        assert final_text(first) == "第一轮"

        second = [e async for e in agent.run_stream(QUERY, continue_session=True)]
        assert final_text(second) == "第二轮"
        assert llm.calls == 4

    async def test_continuation_after_max_turns_gets_a_fresh_allowance(self):
        agent, llm = make_agent([tool_step(), Step("完成了")])
        agent.settings.agent.max_turns = 1
        agent._state.max_turns = 1
        agent._budget = agent._build_budget()

        first = await run(agent, QUERY)
        assert "max_turns_reached" in final_text(first)

        second = [e async for e in agent.run_stream("继续", continue_session=True)]
        assert final_text(second) == "完成了"
        assert llm.calls == 2
