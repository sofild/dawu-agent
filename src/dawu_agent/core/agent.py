"""Enterprise Agent with a state machine, 8 continue sites, and streaming.

Continue sites (every place the loop decides to "continue" instead of ending):

    1. Proactive compaction      — context over budget before the LLM call
    2. Max output tokens         — finish_reason="length", ask the model to go on
    3. Stream interrupted/empty  — retry with a continuation prompt
    4. Tool calls                — execute tools, feed results back
    5. Deterministic verification— inject structured failure as sensor context
    6. Context too long          — reactive compaction, then retry
    7. Rate limited              — fallback model or backoff
    8. Retriable error           — backoff, then retry

Two one-shot final-answer guards sit in front of the final-response exit.
They also "continue", but at most once per session (A) or per failure
streak (B), so they can never loop:

    A. Zero-tool answer          — the model answered without any tool call
                                   although the user's words matched tool triggers
    B. All-tools-failed answer   — the model answered right after a turn in
                                   which every tool call failed (unless the
                                   failures were the user's own permission denies)

Each site reconstructs its inputs from ``AgentRunState`` so a paused or
expired session can be resumed from the session log.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import time
from collections.abc import AsyncGenerator, Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dawu_agent.config.loader import Settings
from dawu_agent.context.compression import CompressionPipeline
from dawu_agent.context.memory import MemoryManager
from dawu_agent.core import context_ops
from dawu_agent.core.budget import Budget, BudgetConfig, DegradationLevel
from dawu_agent.core.errors import ErrorKind, classify_error
from dawu_agent.core.events import (
    AgentEvent,
    AssistantTextEvent,
    CompactionEvent,
    ErrorEvent,
    FinalResponseEvent,
    LLMCallEvent,
    PermissionRequestEvent,
    ProgressEvent,
    StateChangeEvent,
    ToolResultEvent,
    ToolUseEvent,
    TurnEndEvent,
    TurnStartEvent,
    UserMessageEvent,
)
from dawu_agent.core.session import SessionEventLog
from dawu_agent.core.state import AgentRunState, AgentState
from dawu_agent.core.verifier import DefaultVerifierCheck, Verifier
from dawu_agent.data.access import TablePolicy
from dawu_agent.llm.base import ILLMClient, Message, ToolCall
from dawu_agent.llm.factory import LLMClientFactory
from dawu_agent.llm.router import ModelRouter
from dawu_agent.multi.coordinator import Coordinator
from dawu_agent.multi.sub_agent import SubAgent, SubAgentConfig
from dawu_agent.observability.telemetry import TelemetryManager
from dawu_agent.security.audit import AuditLogger
from dawu_agent.security.hooks import HookSystem
from dawu_agent.security.permissions import (
    Action,
    PermissionDecision,
    PermissionManager,
    PermissionMode,
)
from dawu_agent.security.sandbox import SandboxManager
from dawu_agent.tools.base import ConcurrencyMode, ToolResult
from dawu_agent.tools.builtin.code_execute_tool import PythonExecuteTool
from dawu_agent.tools.builtin.data_tools import (
    DataQueryTool,
    DataVisualizeTool,
    ReportGenerateTool,
)
from dawu_agent.tools.builtin.file_tools import (
    FileListTool,
    FileReadTool,
    FileWriteTool,
)
from dawu_agent.tools.builtin.search_tools import (
    BaiduSearchTool,
    BingSearchTool,
    TavilySearchTool,
)
from dawu_agent.tools.builtin.time_aware_hook import search_time_aware_hook
from dawu_agent.tools.mcp.adapter import MCPAdapter
from dawu_agent.tools.registry import ToolRegistry

PermissionResponder = Callable[[PermissionRequestEvent], bool]

_DSPY_OPTIMIZED_PATH = Path(__file__).resolve().parent.parent / "dspy_optimized.json"


class Agent:
    """Enterprise Agent implementing the core reasoning loop.

    Architecture:
    - State machine with explicit states (idle, running, paused, expired, error)
    - 8 continue sites for controlled flow interruption/resumption
    - Async generator for streaming events
    - Session WAL for immutable event logging
    - Multi-agent coordination via Coordinator
    - Security: permission hierarchy (deny > ask > allow), hooks, audit
    """

    def __init__(self, settings: Settings, telemetry: TelemetryManager) -> None:
        self.settings = settings
        self.telemetry = telemetry
        self._state = AgentRunState(max_turns=settings.agent.max_turns)
        self._session_log: SessionEventLog | None = None
        self._llm_client: ILLMClient | None = None
        self._primary_llm_client: ILLMClient | None = None
        # P2-4 场景路由：仅当对应 profile 配置了可用 api_key 时才会切换模型。
        self._model_router: ModelRouter | None = None
        # fast 轮没调工具就给出答案时置位：下一轮强制回主模型重写交付文本。
        self._fast_answer_retry = False
        self._tool_registry = ToolRegistry(
            max_concurrent=settings.tools.max_concurrent_tools,
            max_result_chars=settings.tools.max_result_chars,
        )
        # Connected MCP adapters, kept so shutdown() can close their processes
        self._mcp_adapters: list[MCPAdapter] = []
        # Context management
        self._compression_pipeline: CompressionPipeline | None = None
        self._memory_manager: MemoryManager | None = None
        # Budget tracking with four-level degradation chain
        self._budget: Budget | None = None
        self._budget_downgraded = False
        # (failed, denied, total) tool calls of the most recent tool turn;
        # feeds the all-tools-failed final-answer guard.
        self._last_turn_tools: tuple[int, int, int] = (0, 0, 0)
        # Deterministic verification (CONTINUE-SITE-5)
        self._verifier: Verifier | None = None
        # Security
        self._permission_manager = PermissionManager(
            default_mode=PermissionMode(settings.permissions.default_mode)
        )
        # ASK decisions need an interactive host. Without a responder, or when
        # the host does not answer within the timeout, the call is denied.
        self._permission_responder: PermissionResponder | None = None
        self._permission_timeout_seconds = 0.0
        # (tool_use_id, tool_name, future) of the ASK request awaiting an answer.
        self._pending_permission: tuple[str, str, asyncio.Future[bool]] | None = None
        # Tools approved with "always allow" for the lifetime of this session.
        # Only overrides ASK decisions; DENY still wins.
        self._session_allowed_tools: set[str] = set()
        self._hook_system = HookSystem()
        self._sandbox_manager: SandboxManager | None = None
        self._audit_logger: AuditLogger | None = None
        # Multi-agent
        self._coordinator: Coordinator | None = None
        # DSPy integration
        self._use_dspy: bool = getattr(settings, "use_dspy", True)
        self._agent_reasoner: Any = None
        self._dspy_lm: Any = None
        # Holds background DSPy observation tasks with a strong reference;
        # otherwise Python GC may drop them mid-flight and produce
        # "Task was destroyed but it is pending!" warnings.
        self._dspy_pending_tasks: set[asyncio.Task] = set()
        self._initialized = False
        # P0 observability: per-turn latency/token accumulation & progress counters.
        self._turn_metrics: dict[str, Any] = {}
        self._session_tool_calls = 0
        self._progress_every = 10

    # ── Permission interplay (host ↔ agent) ─────────────────────────────

    def set_permission_responder(
        self, responder: PermissionResponder | None, timeout_seconds: float = 120.0
    ) -> None:
        """Register a host callback that answers ASK decisions.

        The callback receives the :class:`PermissionRequestEvent` and returns
        ``True`` to approve.  ``timeout_seconds`` bounds how long the agent
        waits for an answer that arrives via :meth:`respond_permission`
        instead; ``0`` disables waiting entirely.
        """
        self._permission_responder = responder
        self._permission_timeout_seconds = max(0.0, timeout_seconds)

    def respond_permission(
        self,
        approved: bool,
        tool_use_id: str | None = None,
        *,
        always_allow: bool = False,
    ) -> bool:
        """Answer a pending :class:`PermissionRequestEvent` (non-async).

        ``always_allow=True`` (only meaningful when approving) remembers the
        tool for the rest of this session so later ASK decisions for it are
        auto-approved. Returns ``False`` when no matching request is pending.
        """
        pending = self._pending_permission
        if pending is None:
            return False
        pending_id, pending_tool, future = pending
        if tool_use_id is not None and tool_use_id != pending_id:
            return False
        if not future.done():
            if approved and always_allow:
                self._session_allowed_tools.add(pending_tool)
            future.set_result(bool(approved))
        return True

    async def _await_permission(self, request: PermissionRequestEvent) -> str | None:
        """Resolve an ASK decision. Returns None when approved, else the denial reason.

        Deny wins: no responder, a timeout, or a crashing responder all deny.
        """
        responder = self._permission_responder
        timeout = self._permission_timeout_seconds
        if responder is None and timeout <= 0:
            return "no interactive permission handler available in this host"
        _, _, future = self._pending_permission  # type: ignore[misc]
        try:
            if responder is not None:
                answer = responder(request)
                if inspect.isawaitable(answer):
                    answer = await asyncio.wait_for(answer, timeout or None)
                if answer is not None:
                    return None if answer else "denied by responder"
            if timeout > 0:
                approved = await asyncio.wait_for(future, timeout)
                return None if approved else "denied by user"
        except asyncio.TimeoutError:
            self.telemetry.logger.warning(
                "permission.request_timeout", tool=request.tool_name
            )
            return f"no user decision within {timeout:.0f}s"
        except Exception as e:  # responder bugs must not kill the session
            self.telemetry.logger.warning(
                "permission.responder_failed", tool=request.tool_name, error=str(e)
            )
            return "permission responder failed"
        finally:
            self._pending_permission = None
        return "denied"

    def _open_permission_request(self, tc: ToolCall, reason: str) -> PermissionRequestEvent:
        loop = asyncio.get_running_loop()
        self._pending_permission = (tc.id, tc.name, loop.create_future())
        return PermissionRequestEvent(
            tool_name=tc.name, tool_input=tc.arguments, tool_use_id=tc.id, reason=reason
        )

    # ── Lifecycle ───────────────────────────────────────────────────────

    async def initialize(self, *, session_id: str | None = None) -> None:
        """Initialize agent subsystems.

        ``session_id`` names the WAL file under ``sessions/``; hosts such as the
        Web UI pass their own stable ID so a conversation can be listed and
        replayed later.  Without it a random UUID is used as before.
        """
        if self._initialized:
            return

        self.telemetry.logger.info("agent.initializing")

        self._llm_client = LLMClientFactory.create(self.settings.llm)
        self._primary_llm_client = self._llm_client
        self._model_router = ModelRouter(
            self.settings.llm,
            scenario_map=self.settings.agent.scenario_models,
        )

        self._session_log = SessionEventLog(session_id=session_id)

        if self._llm_client:
            self._compression_pipeline = CompressionPipeline(
                llm_client=self._llm_client,
                token_counter=self._llm_client.count_tokens,
            )

        # Budget tracker: explicit `agent.budget` wins; otherwise only the
        # turn limit is enforced (all other caps unlimited).
        self._budget = self._build_budget()

        self._verifier = Verifier()
        self._verifier.register_check(DefaultVerifierCheck())

        if self.settings.enable_vector_memory:
            self._memory_manager = MemoryManager()
            await self._memory_manager.initialize()

        if self.settings.enable_sandbox:
            self._sandbox_manager = SandboxManager()
        self._audit_logger = AuditLogger()

        # User permission rules: the rule level is derived from its action so
        # deny always outranks ask and allow.
        for rule in self.settings.permissions.rules.get("settings", []) or []:
            self._permission_manager.add_rule(
                pattern=rule.get("pattern", ""),
                action=Action(rule.get("action", "ask")),
                scope=rule.get("scope", "tool"),
                target=rule.get("target"),
            )

        if self.settings.enable_multi_agent and self._llm_client:
            self._coordinator = Coordinator(
                llm_client=self._llm_client,
                max_sub_agents=self.settings.multi_agent.max_sub_agents,
            )

        self._data_subsystem: Any = None
        self._register_builtin_tools()
        # 链路 B (data_plan_and_execute) shares the agent's LLM client for
        # intent parsing / SQL generation inside the analyst.
        if self._data_subsystem is not None:
            self._data_subsystem.llm = self._llm_client

        await self._hook_system.register("PreToolUse", search_time_aware_hook, priority=30)

        await self._connect_mcp_servers()

        if self._use_dspy and self._llm_client:
            self._configure_dspy()

        self._initialized = True
        self._state.status = AgentState.IDLE
        self.telemetry.logger.info(
            "agent.initialized",
            session_id=self._session_log.session_id,
        )

    def _build_budget(self) -> Budget:
        budget_cfg = self.settings.agent.budget
        if budget_cfg:
            allowed = BudgetConfig.__dataclass_fields__
            return Budget(BudgetConfig(**{k: v for k, v in budget_cfg.items() if k in allowed}))
        # 未显式配置会话预算时不设上限；单次用户消息内的轮次上限由
        # AgentRunState.check_expired() 按 max_turns 执行，并在每次新输入时重置。
        return Budget(BudgetConfig())

    def _configure_dspy(self) -> None:
        try:
            from dawu_agent.dspy_integration import configure_dspy

            self._dspy_lm = configure_dspy(self._llm_client, self.settings.llm.model)
            if _DSPY_OPTIMIZED_PATH.exists():
                from dawu_agent.dspy_integration.optimizer import load_optimized_module
                self._agent_reasoner = load_optimized_module(str(_DSPY_OPTIMIZED_PATH))
            else:
                from dawu_agent.dspy_integration.modules import AgentReasoner
                self._agent_reasoner = AgentReasoner()
            self.telemetry.logger.info("dspy.configured")
        except Exception as e:
            self._use_dspy = False
            self.telemetry.logger.warning("dspy.config_failed", error=str(e))

    def _register_builtin_tools(self) -> None:
        """Register all built-in tools."""
        core_tools = [
            FileReadTool(),
            FileWriteTool(),
            FileListTool(),
            DataQueryTool(),
            DataVisualizeTool(),
            ReportGenerateTool(),
            PythonExecuteTool(),
            BingSearchTool(),
            BaiduSearchTool(),
            TavilySearchTool(),
        ]
        for tool in core_tools:
            self._tool_registry.register(tool, core=True)

        # Data subsystem (external databases): built from the `data:` config
        # section. A broken catalog path must never prevent agent start-up.
        from dawu_agent.data.context import DataSubsystem
        from dawu_agent.tools.builtin.db_tools import (
            CrossSourceQueryTool,
            DataCheckAvailabilityTool,
            DataPlanAndExecuteTool,
            DBConnectTool,
            DescribeTableTool,
            ListSourcesTool,
            LookupMetricTool,
            ProfileColumnTool,
            RunQueryRecipeTool,
            RunReadOnlySQLTool,
            SaveQueryRecipeTool,
            SaveVerifiedQueryTool,
            SearchCatalogTool,
            SearchKnowledgeTool,
            SurveyDatasourceTool,
        )

        try:
            self._data_subsystem = DataSubsystem.from_settings(self.settings)
            # Data-scope DENY rules reach into SQL validation (table-level).
            self._data_subsystem.executor.table_policy = TablePolicy.from_rules(
                self._permission_manager.get_effective_rules()
            )
        except Exception as e:  # noqa: BLE001 - logged, agent stays functional
            self.telemetry.logger.warning("data.subsystem_init_failed", error=str(e))
            self._data_subsystem = None
        data_tools = [
            ListSourcesTool(self._data_subsystem),
            DBConnectTool(self._data_subsystem),
            SurveyDatasourceTool(self._data_subsystem),
            DataCheckAvailabilityTool(self._data_subsystem),
            DataPlanAndExecuteTool(self._data_subsystem),
            DescribeTableTool(self._data_subsystem),
            SearchCatalogTool(self._data_subsystem),
            SearchKnowledgeTool(self._data_subsystem),
            LookupMetricTool(self._data_subsystem),
            ProfileColumnTool(self._data_subsystem),
            RunReadOnlySQLTool(self._data_subsystem),
            SaveVerifiedQueryTool(self._data_subsystem),
            CrossSourceQueryTool(self._data_subsystem),
            SaveQueryRecipeTool(self._data_subsystem),
            RunQueryRecipeTool(self._data_subsystem),
        ]
        for tool in data_tools:
            self._tool_registry.register(tool)
        # Trigger words keep the data tools reachable without making them
        # core (preserves the stable prompt-cache prefix).
        self._tool_registry.register_triggers(
            "run_readonly_sql",
            ["SQL", "sql", "数据库", "查询", "取数", "统计", "多少", "数据"],
        )
        self._tool_registry.register_triggers(
            "describe_table", ["表结构", "字段", "列名", "describe", "schema"]
        )
        self._tool_registry.register_triggers(
            "list_sources", ["数据源", "数据库列表", "data source", "连接"]
        )
        self._tool_registry.register_triggers("db_connect", ["连接数据库", "添加数据源", "接入"])
        self._tool_registry.register_triggers(
            "survey_datasource",
            ["调研", "分析数据结构", "梳理表关系", "数据地图", "存档表结构", "survey"],
        )
        self._tool_registry.register_triggers(
            "search_catalog", ["哪些表", "哪张表", "字段含义", "数据字典", "表关系", "catalog"]
        )
        self._tool_registry.register_triggers(
            "search_knowledge", ["知识库", "口径", "业务规则", "文档", "说明文档", "knowledge"]
        )
        self._tool_registry.register_triggers(
            "lookup_metric", ["指标", "度量", "metric", "GMV", "转化率", "口径是什么"]
        )
        self._tool_registry.register_triggers(
            "save_verified_query", ["保存查询", "记下这个SQL", "verified query", "固化查询"]
        )
        self._tool_registry.register_triggers(
            "save_query_recipe", ["保存配方", "固化解法", "存为配方", "recipe"]
        )
        self._tool_registry.register_triggers(
            "run_query_recipe", ["配方", "复跑", "按上次方法", "recipe"]
        )
        data_qa_triggers = ["分析", "多少", "统计", "总额", "平均", "排名", "趋势", "占比"]
        self._tool_registry.register_triggers(
            "data_plan_and_execute", data_qa_triggers + ["指标", "报表", "图表"]
        )
        self._tool_registry.register_triggers(
            "data_check_availability", ["能否回答", "能不能算", "有没有数据", "数据是否支持"]
        )
        self._tool_registry.register_triggers(
            "profile_column", ["数据质量", "空值率", "值分布", "profile", "画像"]
        )
        self._tool_registry.register_triggers(
            "cross_source_query", ["跨库", "跨数据源", "跨源", "cross source", "两个库"]
        )

        # Auto-discover SKILL.md-based skills from ./skills and register each
        # as a single tool. Trigger keywords are stored on the registry so
        # that `get_for_llm(context_hint=...)` force-includes a skill tool
        # when the user prompt contains any of its trigger words.
        try:
            from dawu_agent.tools.skill_loader import SkillLoader
            loaded = SkillLoader(skills_dir="skills").register_all(self._tool_registry)
            self.telemetry.logger.info("skills.loaded", count=loaded)
        except Exception as e:
            self.telemetry.logger.error("skills.load_failed", error=str(e))

    async def _connect_mcp_servers(self) -> None:
        """Connect to configured MCP servers (``tools.mcp_servers``).

        Each server is isolated: a missing binary or a handshake that never
        completes is logged and skipped, never fatal to agent start-up.
        """
        timeout = self.settings.tools.mcp_connect_timeout_seconds
        for server_config in self.settings.tools.mcp_servers:
            if not server_config.get("enabled", True):
                self.telemetry.logger.info(
                    "mcp.skipped_disabled", server=server_config.get("name")
                )
                continue
            adapter = MCPAdapter(server_config)
            try:
                await asyncio.wait_for(adapter.connect(), timeout=timeout)
                mcp_tools = adapter.wrap_tools()
                for tool in mcp_tools:
                    self._tool_registry.register(tool)
                self._mcp_adapters.append(adapter)
                self.telemetry.logger.info(
                    "mcp.connected",
                    server=server_config.get("name"),
                    tools_count=len(mcp_tools),
                )
            except Exception as e:
                self.telemetry.logger.error(
                    "mcp.connection_failed",
                    server=server_config.get("name"),
                    error=f"{type(e).__name__}: {e}",
                )
                with contextlib.suppress(Exception):
                    await adapter.disconnect()

    async def _disconnect_mcp_servers(self) -> None:
        for adapter in self._mcp_adapters:
            try:
                await adapter.disconnect()
            except Exception as e:
                self.telemetry.logger.error(
                    "mcp.disconnect_failed", server=adapter.name, error=str(e)
                )
        self._mcp_adapters = []

    async def shutdown(self) -> None:
        """Gracefully shutdown agent."""
        self.telemetry.logger.info("agent.shutting_down")

        if self._memory_manager:
            try:
                stats = await self._memory_manager.auto_dream(self._llm_client)
                self.telemetry.logger.info("memory.auto_dream", stats=stats)
            except Exception as e:
                self.telemetry.logger.error("memory.auto_dream_failed", error=str(e))

        await self._disconnect_mcp_servers()
        self._state.status = AgentState.IDLE

    async def run_turn(self, user_input: str) -> str:
        """Execute a single agent turn (synchronous wrapper)."""
        parts: list[str] = []
        async for event in self.run_stream(user_input):
            if isinstance(event, AssistantTextEvent):
                parts.append(event.content)
            elif isinstance(event, FinalResponseEvent):
                parts.append(event.text)
            elif isinstance(event, ErrorEvent):
                raise RuntimeError(f"{event.error_type}: {event.detail}")
        return "".join(parts)

    # ── Main loop ───────────────────────────────────────────────────────

    async def run_stream(
        self,
        user_input: str,
        *,
        continue_session: bool = False,
    ) -> AsyncGenerator[AgentEvent, None]:
        """Execute agent turn with streaming events and 8 continue sites.

        Args:
            user_input: The user's message.
            continue_session: If True, append the user message to the
                existing conversation history (compressed to a digest)
                instead of starting a new session.
        """
        if not self._initialized or self._llm_client is None or self._session_log is None:
            yield ErrorEvent(error_type="not_initialized", action="abort")
            return

        if self._state.status == AgentState.RUNNING:
            yield ErrorEvent(error_type="already_running", action="abort")
            return

        # 每轮开始都清掉「fast 试探后需主模型重写」的一次性标记。
        self._fast_answer_retry = False

        # Ensure state is reset to IDLE if the generator is closed early
        # (e.g., consumer raised on an ErrorEvent). Otherwise consecutive
        # turns would be rejected with `already_running`.
        try:
            if continue_session and self._state.messages:
                self._state.status = AgentState.RUNNING
                self._state.turn_number = 0
                self._state.consecutive_errors = 0
                self._state.has_attempted_reactive_compact = False
                self._state.session_started_at = time.monotonic()
                self._state.reset_answer_guards()
                self._last_turn_tools = (0, 0, 0)
                yield StateChangeEvent(old="idle", new="running")
                self._session_log.append(StateChangeEvent(old="idle", new="running"))

                user_msg = UserMessageEvent(content=user_input)
                self._session_log.append(user_msg)
                yield user_msg

                # The previous session may hold 20+ tool calls; carrying them
                # over verbatim bloats the context and invites retries of
                # failed calls. Compress them into "已试过 X，结果 Y".
                compressed = context_ops.compress_session_history(
                    self._state.messages, user_input
                )
                self._state.messages = [
                    *compressed,
                    Message(role="user", content=user_input),
                ]
            else:
                self._state.reset_for_new_session()
                yield StateChangeEvent(old="idle", new="running")
                self._session_log.append(StateChangeEvent(old="idle", new="running"))

                user_msg = UserMessageEvent(content=user_input)
                self._session_log.append(user_msg)
                yield user_msg

                memory_context = ""
                # Memory recall is non-critical: skipped once the budget says so.
                if self._memory_manager and not self._budget_should_skip_non_critical():
                    memories = await self._memory_manager.get_relevant_memories(
                        messages=[Message(role="user", content=user_input)],
                        current_task=user_input,
                    )
                    memory_context = self._memory_manager.format_for_context(memories)

                self._state.messages = [
                    Message(role="system", content=self._build_system_prompt(
                        user_input, memory_context
                    )),
                    Message(role="user", content=user_input),
                ]

            # 压缩阈值使用上下文有效预算（context_token_budget），未配置时
            # 回落到 max_tokens_per_session（兼容旧配置）。
            max_tokens = (
                self.settings.agent.context_token_budget
                or self.settings.agent.max_tokens_per_session
            )

            # NEVER-EXITING MAIN LOOP
            while True:
                # Check pause
                if self._state.pause_requested:
                    self._state.status = AgentState.PAUSED
                    yield StateChangeEvent(old="running", new="paused")
                    await self._wait_for_resume()
                    self._state.status = AgentState.RUNNING
                    yield StateChangeEvent(old="paused", new="running")

                expire_reason = self._state.check_expired()
                if expire_reason:
                    self._state.status = AgentState.EXPIRED
                    yield StateChangeEvent(old="running", new="expired", reason=expire_reason)
                    self._session_log.append(
                        StateChangeEvent(old="running", new="expired", reason=expire_reason)
                    )
                    yield FinalResponseEvent(
                        text=f'会话已结束（{expire_reason}）。您可以输入"继续"让我接着完成。'
                    )
                    break

                # Budget degradation chain
                budget_abort = self._apply_budget_degradation()
                if budget_abort:
                    abort_reason = self._budget.abort_reason() if self._budget else "budget"
                    self._state.status = AgentState.EXPIRED
                    yield StateChangeEvent(
                        old="running", new="expired", reason=f"budget_aborted: {abort_reason}"
                    )
                    self._session_log.append(
                        StateChangeEvent(
                            old="running", new="expired", reason=f"budget: {abort_reason}"
                        )
                    )
                    yield FinalResponseEvent(
                        text=f'预算已耗尽（{abort_reason}），会话终止。您可以输入"继续"重试。'
                    )
                    break

                self._state.turn_number += 1
                turn_start = time.monotonic()
                self._turn_metrics = {
                    "llm_ms": 0,
                    "ttft_ms": 0,
                    "tool_ms": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "output_tokens": 0,
                }
                turn_start_event = TurnStartEvent(turn=self._state.turn_number)
                self._session_log.append(turn_start_event)
                yield turn_start_event

                try:
                    # -----------------------------------------------------------
                    # CONTINUE SITE 1: Proactive compaction
                    # -----------------------------------------------------------
                    # P2-1: stale (non-recent) oversized tool results collapse to
                    # one-line digests before the full pipeline runs. Pure
                    # function over messages; keeps tool_call_id pairing intact.
                    before_digest = self._llm_client.count_tokens(self._state.messages)
                    digested = context_ops.digest_stale_tool_results(
                        self._state.messages,
                        keep_recent=self.settings.agent.stale_tool_keep_recent,
                        min_chars=self.settings.agent.stale_tool_min_chars,
                    )
                    if digested is not self._state.messages:
                        self._state.messages = digested
                        after_digest = self._llm_client.count_tokens(self._state.messages)
                        yield CompactionEvent(
                            detail=(
                                f"Stale tool results digested: "
                                f"{before_digest} → {after_digest} tokens"
                            )
                        )
                        if self._audit_logger:
                            self._audit_logger.log_compression(
                                level=0,
                                input_tokens=before_digest,
                                output_tokens=after_digest,
                                duration_ms=0,
                            )

                    token_count = self._llm_client.count_tokens(self._state.messages)
                    if self._compression_pipeline and (
                        self._compression_pipeline.should_compress(
                            self._state.messages, max_tokens
                        )
                        or self._budget_should_force_compress()
                    ):
                        yield CompactionEvent(detail=f"Token count {token_count} exceeds threshold")
                        result = await self._compression_pipeline.compact(
                            self._state.messages, max_tokens, reason="proactive"
                        )
                        self._state.messages = result.messages
                        if self._audit_logger:
                            self._audit_logger.log_compression(
                                level=result.level_used,
                                input_tokens=token_count,
                                output_tokens=self._llm_client.count_tokens(result.messages),
                                duration_ms=0,
                            )

                    # -----------------------------------------------------------
                    # Call LLM with streaming.  The DSPy path only adds an
                    # optional, fire-and-forget observation hook; the actual
                    # call is always the native chat_stream + tools protocol.
                    # -----------------------------------------------------------
                    tools = self._tool_registry.get_for_llm(context_hint=user_input)
                    self._log_skill_priority_event()

                    # Let the model see its own failure patterns so it does
                    # not repeat them (derived from history, never hard-coded).
                    self._state.messages = context_ops.inject_failed_actions_block(
                        self._state.messages
                    )

                    if self._use_dspy and self._agent_reasoner and self.settings.agent.dspy_observe:
                        self._spawn_dspy_observation(user_input, tools)

                    accumulated_text: list[str] = []
                    tool_calls_buffer: list[ToolCall] = []
                    last_finish_reason: str | None = None
                    # P0-1: time the streaming call (TTFT + total) and collect usage.
                    llm_started = time.perf_counter()
                    first_chunk_at: float | None = None
                    stream_usage: dict[str, int] = {}

                    # P2-4 场景路由：工具调用后的“观察→下一步”轮走 fast profile；
                    # 仅在对应 profile 配置了 api_key 时生效，否则沿用原客户端。
                    llm_for_call = self._client_for_turn()
                    # fast 轮只是探路：它的文字先不外发，等确认它确实要调工具再补发，
                    # 若它直接给出答案则整体丢弃并交回主模型重写（见下方 probe 分支）。
                    fast_probe = llm_for_call is not self._llm_client
                    async for chunk in llm_for_call.chat_stream(
                        messages=self._state.messages,
                        tools=tools if tools else None,
                    ):
                        if first_chunk_at is None and (chunk.content or chunk.tool_call):
                            first_chunk_at = time.perf_counter()
                        if chunk.usage:
                            stream_usage.update(chunk.usage)
                        if chunk.content:
                            accumulated_text.append(chunk.content)
                            if not fast_probe:
                                text_event = AssistantTextEvent(content=chunk.content)
                                self._session_log.append(text_event)
                                yield text_event
                        if chunk.tool_call:
                            tool_calls_buffer.append(chunk.tool_call)
                            tool_event = ToolUseEvent(
                                tool_name=chunk.tool_call.name,
                                tool_input=chunk.tool_call.arguments,
                                tool_use_id=chunk.tool_call.id,
                            )
                            self._session_log.append(tool_event)
                            yield tool_event
                        if chunk.finish_reason:
                            last_finish_reason = chunk.finish_reason
                            final_text_chunk = "".join(accumulated_text)
                            if final_text_chunk and not fast_probe:
                                final_event = AssistantTextEvent(
                                    content=final_text_chunk, is_final=True
                                )
                                self._session_log.append(final_event)

                    llm_elapsed_ms = int((time.perf_counter() - llm_started) * 1000)
                    ttft_ms = (
                        int((first_chunk_at - llm_started) * 1000)
                        if first_chunk_at is not None
                        else llm_elapsed_ms
                    )
                    output_tokens = int(stream_usage.get("completion_tokens", 0) or 0)
                    prompt_tokens_actual = int(stream_usage.get("prompt_tokens", 0) or 0)
                    cached_tokens = int(stream_usage.get("cached_tokens", 0) or 0)
                    reasoning_tokens = int(stream_usage.get("reasoning_tokens", 0) or 0)
                    self._record_turn_llm_metrics(
                        llm_ms=llm_elapsed_ms,
                        ttft_ms=ttft_ms,
                        prompt_tokens=prompt_tokens_actual or token_count,
                        cached_tokens=cached_tokens,
                        output_tokens=output_tokens,
                    )
                    llm_call_event = LLMCallEvent(
                        turn=self._state.turn_number,
                        duration_ms=llm_elapsed_ms,
                        ttft_ms=ttft_ms,
                        prompt_tokens=prompt_tokens_actual or token_count,
                        cached_tokens=cached_tokens,
                        output_tokens=output_tokens,
                        reasoning_tokens=reasoning_tokens,
                        finish_reason=last_finish_reason or "",
                        tool_calls=len(tool_calls_buffer),
                    )
                    self._session_log.append(llm_call_event)

                    final_text = "".join(accumulated_text)
                    self._record_llm_spend(token_count, final_text, tool_calls_buffer)

                    # -----------------------------------------------------------
                    # P2-4: fast only decides the next step. If it answered
                    # instead of calling a tool, that text must not become the
                    # deliverable: discard it (messages untouched) and force the
                    # primary model to write the answer on the next turn. When
                    # it did call tools, flush the buffered text now that the
                    # outcome is known.
                    # -----------------------------------------------------------
                    if fast_probe:
                        if not tool_calls_buffer:
                            self._fast_answer_retry = True
                            continue
                        if final_text:
                            probe_text = AssistantTextEvent(content=final_text)
                            self._session_log.append(probe_text)
                            yield probe_text
                            self._session_log.append(
                                AssistantTextEvent(content=final_text, is_final=True)
                            )

                    # -----------------------------------------------------------
                    # Per-turn tool call cap.  Too many calls in one assistant
                    # message means the model is looping; keep the first
                    # `max_tool_calls` and nudge it to synthesize afterwards.
                    # -----------------------------------------------------------
                    max_tool_calls = self.settings.agent.max_tool_calls_per_turn
                    dropped_nudge_pending = False
                    if len(tool_calls_buffer) > max_tool_calls:
                        truncated = tool_calls_buffer[max_tool_calls:]
                        tool_calls_buffer = tool_calls_buffer[:max_tool_calls]
                        dropped_names = ",".join(sorted({tc.name for tc in truncated})) or "unknown"
                        yield ErrorEvent(
                            error_type="tool_call_limit",
                            turn=self._state.turn_number,
                            action="truncate",
                            detail=(
                                f"单轮工具调用数 {len(tool_calls_buffer) + len(truncated)} "
                                f"超过上限 {max_tool_calls}，已丢弃 {len(truncated)} 个 "
                                f"({dropped_names})。请基于已有工具结果总结输出。"
                            ),
                        )
                        # Persist the dropped calls as text-only reasoning.
                        self._state.messages = [
                            *self._state.messages,
                            Message(
                                role="assistant",
                                content=final_text,
                                tool_calls=list(tool_calls_buffer),
                            ),
                        ]
                        dropped_nudge_pending = True

                    # -----------------------------------------------------------
                    # CONTINUE SITE 2: Max output tokens (finish_reason="length")
                    # The model was cut off without an exception; append the
                    # partial text and ask it to continue.
                    # -----------------------------------------------------------
                    if last_finish_reason == "length" and not tool_calls_buffer:
                        if final_text:
                            self._state.messages = [
                                *self._state.messages,
                                Message(role="assistant", content=final_text),
                            ]
                        self._state.messages = [
                            *self._state.messages,
                            Message(
                                role="user", content="Please continue from where you left off."
                            ),
                        ]
                        self._state.consecutive_errors += 1
                        yield ErrorEvent(
                            error_type="max_output_tokens",
                            turn=self._state.turn_number,
                            action="continue_prompt",
                        )
                        continue

                    # -----------------------------------------------------------
                    # CONTINUE SITE 3: Stream interrupted / empty response
                    # No finish_reason (connection drop), or an empty reply
                    # with or without tool results — never accept "" as the
                    # final answer. Retry with a continuation prompt.
                    # -----------------------------------------------------------
                    has_tool_results = any(m.role == "tool" for m in self._state.messages)
                    if not tool_calls_buffer and (
                        last_finish_reason is None or not final_text
                    ):
                        if self._state.check_max_errors():
                            self._state.status = AgentState.ERROR
                            yield StateChangeEvent(
                                old="running", new="error",
                                reason="max_consecutive_errors: empty_response",
                            )
                            yield FinalResponseEvent(
                                text='模型多次返回空回复，会话已终止。您可以输入"继续"让我重试。'
                            )
                            break

                        reason = (
                            "stream_interrupted" if last_finish_reason is None else "empty_response"
                        )
                        continuation = (
                            "Please continue. Provide your analysis based on the "
                            "tool results above."
                            if has_tool_results
                            else "Your last reply was empty. Answer the user's request; "
                            "call a tool first if you need data."
                        )
                        self._state.messages = [
                            *self._state.messages,
                            Message(role="user", content=continuation),
                        ]
                        self._state.consecutive_errors += 1
                        yield ErrorEvent(
                            error_type=reason,
                            turn=self._state.turn_number,
                            action="continue_prompt",
                        )
                        continue

                    # -----------------------------------------------------------
                    # CONTINUE SITE 4: Tool calls
                    # -----------------------------------------------------------
                    if tool_calls_buffer:
                        # OpenAI protocol: every `tool` message must follow an
                        # assistant message whose tool_calls list carries the
                        # matching id; strict gateways reject otherwise.
                        self._state.messages = [
                            *self._state.messages,
                            Message(
                                role="assistant",
                                content=final_text,
                                tool_calls=list(tool_calls_buffer),
                            ),
                        ]

                        turn_failed = turn_denied = 0
                        decisions = [
                            self._check_tool_permission(tc) for tc in tool_calls_buffer
                        ]
                        results_by_idx: list[tuple[ToolResult, bool] | None] = [
                            None
                        ] * len(tool_calls_buffer)
                        tool_ms_by_idx: list[int] = [0] * len(tool_calls_buffer)

                        parallel_batch: list[int] = []
                        for idx, tc in enumerate(tool_calls_buffer):
                            decision = decisions[idx]
                            tool = self._tool_registry.get(tc.name)
                            parallel_ok = (
                                decision.action == Action.ALLOW
                                and tool is not None
                                and tool.concurrency_mode == ConcurrencyMode.READ_ONLY
                            )
                            if parallel_ok:
                                parallel_batch.append(idx)
                                continue
                            if parallel_batch:
                                await self._run_parallel_tools(
                                    parallel_batch,
                                    tool_calls_buffer,
                                    user_input,
                                    results_by_idx,
                                    tool_ms_by_idx,
                                )
                                parallel_batch = []
                            if decision.action == Action.DENY:
                                results_by_idx[idx] = (
                                    ToolResult.error(
                                        f"Permission denied: {decision.reason}"
                                    ),
                                    True,
                                )
                            elif decision.action == Action.ASK:
                                # ASK is a real gate: emit the request, then wait
                                # for the host to answer (deny on timeout). ASK
                                # calls always run serially, in original order.
                                request = self._open_permission_request(tc, decision.reason)
                                self._session_log.append(request)
                                yield request
                                denial = await self._await_permission(request)
                                started_call = time.perf_counter()
                                res = await self._run_approved_tool(tc, user_input, denial)
                                elapsed_ms = int((time.perf_counter() - started_call) * 1000)
                                tool_ms_by_idx[idx] = elapsed_ms
                                results_by_idx[idx] = (res, denial is not None)
                            else:
                                started_call = time.perf_counter()
                                res = await self._run_approved_tool(tc, user_input, None)
                                el_ms = int((time.perf_counter() - started_call) * 1000)
                                self._record_turn_tool_ms(el_ms)
                                tool_ms_by_idx[idx] = el_ms
                                results_by_idx[idx] = (res, False)
                        if parallel_batch:
                            await self._run_parallel_tools(
                                parallel_batch,
                                tool_calls_buffer,
                                user_input,
                                results_by_idx,
                                tool_ms_by_idx,
                            )

                        # Emit events and write tool messages in the ORIGINAL
                        # tool_calls order (strict OpenAI-protocol pairing).
                        for idx, tc in enumerate(tool_calls_buffer):
                            entry = results_by_idx[idx]
                            result, denied = entry if entry is not None else (
                                ToolResult.error("Tool call did not produce a result"), False
                            )
                            if not result.success:
                                turn_failed += 1
                                turn_denied += int(denied)
                            content = self._tool_registry.render_result(result)

                            result_event = ToolResultEvent(
                                tool_use_id=tc.id,
                                content=content,
                                is_error=not result.success,
                                tool_ms=tool_ms_by_idx[idx],
                            )
                            self._session_log.append(result_event)
                            yield result_event

                            self._state.messages = [
                                *self._state.messages,
                                Message(role="tool", content=content, tool_call_id=tc.id),
                            ]

                        # P0-3: stage progress milestone every N tool calls.
                        prev_calls = self._session_tool_calls
                        self._session_tool_calls += len(tool_calls_buffer)
                        if (
                            self._progress_every > 0
                            and self._session_tool_calls // self._progress_every
                            > prev_calls // self._progress_every
                        ):
                            progress_event = ProgressEvent(
                                detail=(
                                    f"已执行 {self._session_tool_calls} 次工具调用，继续分析中…"
                                ),
                                tool_count=self._session_tool_calls,
                            )
                            self._session_log.append(progress_event)
                            yield progress_event

                        self._state.consecutive_errors = 0
                        self._recover_primary_client()
                        self._emit_turn_end(turn_start)
                        # Per-turn outcome feeds the all-tools-failed answer guard.
                        self._last_turn_tools = (turn_failed, turn_denied, len(tool_calls_buffer))
                        if turn_failed < len(tool_calls_buffer):
                            self._state.failed_tools_nudge_done = False
                        if dropped_nudge_pending:
                            self._state.messages = [
                                *self._state.messages,
                                Message(
                                    role="user",
                                    content=(
                                        "本轮已超过单次最大工具调用次数；"
                                        "请基于已收集到的工具结果直接给出总结回答，"
                                        "不要再调用任何工具。"
                                    ),
                                ),
                            ]
                        continue

                    # -----------------------------------------------------------
                    # No tool calls — final response, behind two one-shot guards
                    # -----------------------------------------------------------
                    if final_text:
                        self._state.messages = [
                            *self._state.messages,
                            Message(role="assistant", content=final_text),
                        ]

                    # GUARD A: the model never called a tool although the user's
                    # words matched registered tool triggers (runtime-derived,
                    # never hard-coded). One nudge per session, then accept.
                    matched_tools = self._tool_registry.skill_triggers_match(user_input)
                    if (
                        matched_tools
                        and not has_tool_results
                        and not self._state.zero_tool_nudge_done
                    ):
                        self._state.zero_tool_nudge_done = True
                        self._state.messages = [
                            *self._state.messages,
                            Message(
                                role="user",
                                content=(
                                    "你还没有调用任何工具，但用户的问题匹配到了可用工具："
                                    f"{', '.join(sorted(matched_tools))}。"
                                    "如果回答需要外部数据或操作，请先调用相应工具再作答；"
                                    "如果确认不需要工具，请直接给出最终回答。"
                                ),
                            ),
                        ]
                        yield ErrorEvent(
                            error_type="zero_tool_answer",
                            turn=self._state.turn_number,
                            action="nudge",
                            detail="matched tools: " + ", ".join(sorted(matched_tools)),
                        )
                        self._emit_turn_end(turn_start)
                        continue

                    # GUARD B: the model answered right after a turn in which
                    # every tool call failed. The user's own permission denies
                    # are a legitimate reason to answer, so they do not count.
                    failed, denied, total = self._last_turn_tools
                    if (
                        total
                        and failed == total
                        and denied < total
                        and not self._state.failed_tools_nudge_done
                    ):
                        self._state.failed_tools_nudge_done = True
                        self._state.messages = [
                            *self._state.messages,
                            Message(
                                role="user",
                                content=(
                                    f"上一轮 {failed} 个工具调用全部失败。请二选一："
                                    "(1) 修正参数后重试；"
                                    "(2) 明确告知用户无法获取所需数据及原因。"
                                    "不要在缺少数据的情况下给出结论或编造数字。"
                                ),
                            ),
                        ]
                        yield ErrorEvent(
                            error_type="failed_tools_answer",
                            turn=self._state.turn_number,
                            action="nudge",
                            detail=f"{failed} tool call(s) failed",
                        )
                        self._emit_turn_end(turn_start)
                        continue

                    self._state.status = AgentState.IDLE
                    self._recover_primary_client()
                    yield StateChangeEvent(old="running", new="idle", reason="complete")
                    yield FinalResponseEvent(text=final_text)
                    self._emit_turn_end(turn_start)
                    break

                except Exception as e:
                    async for event in self._recover_from_error(
                        e, max_tokens=max_tokens, turn_start=turn_start
                    ):
                        yield event
                        if isinstance(event, StateChangeEvent) and event.new in (
                            "error", "expired",
                        ):
                            return
                    continue
        finally:
            if self._state.status == AgentState.RUNNING:
                self._state.status = AgentState.IDLE

    # ── Tool execution with permission / hook / verification ────────────

    def _check_tool_permission(self, tc: ToolCall) -> PermissionDecision:
        """Evaluate the permission hierarchy for one tool call (and audit it)."""
        decision = self._permission_manager.check_permission(tc.name, tc.arguments)
        # Session-level "always allow" upgrades ASK to ALLOW; DENY (hardcoded
        # or user rule) and plan mode are never overridden.
        if decision.action == Action.ASK and tc.name in self._session_allowed_tools:
            decision = PermissionDecision(
                action=Action.ALLOW,
                reason="session allow: approved for this session",
                decision_chain=decision.decision_chain,
            )
        if self._audit_logger:
            self._audit_logger.log_permission_check(
                tool_name=tc.name,
                tool_input=tc.arguments,
                decision=decision.action.value,
                reason=decision.reason,
                decision_chain=decision.decision_chain,
            )
        return decision

    async def _run_approved_tool(
        self, tc: ToolCall, user_input: str, denial: str | None
    ) -> ToolResult:
        """Hooks → execute → post-hook → deterministic verification.

        ``denial`` is None when the call was approved, otherwise the reason
        the ASK decision was refused (rendered into the tool result).
        """
        if denial is not None:
            return ToolResult.error(f"Permission denied: {denial}")

        modified_input = await self._hook_system.execute_pre(
            tc.name, tc.arguments, context={"user_input": user_input}
        )
        if isinstance(modified_input, dict) and modified_input.get("_hook_denied"):
            return ToolResult.error(
                f"Hook denied: {modified_input.get('_hook_reason', 'unknown')}"
            )

        result = await self._tool_registry.execute(tc.name, modified_input)
        result = await self._hook_system.execute_post(tc.name, modified_input, result)

        # CONTINUE SITE 5: deterministic verification of a "successful" result.
        if self._verifier and result.success:
            v_result = self._verifier.verify(tc.name, tc.arguments, result)
            if not v_result.passed:
                sensor_msg = f"[VERIFICATION FAILED] {v_result.failure_detail}"
                if v_result.suggested_fix:
                    sensor_msg += f" Suggested fix: {v_result.suggested_fix}"
                result = ToolResult.error(sensor_msg)
        return result

    # ── Budget helpers ──────────────────────────────────────────────────

    def _apply_budget_degradation(self) -> bool:
        """Advance the degradation chain; return True when the session must abort."""
        if not self._budget:
            return False
        self._budget.record_turn()
        level = self._budget.check()
        if level == DegradationLevel.ABORT:
            return True
        if level >= DegradationLevel.MODEL_DOWNGRADE and not self._budget_downgraded:
            self._budget_downgraded = True
            fallback_profile = self.settings.llm.get_fallback()
            if fallback_profile:
                self._llm_client = LLMClientFactory.create(fallback_profile)
                self.telemetry.logger.info(
                    "budget.model_downgraded", model=fallback_profile.name
                )
        if level >= DegradationLevel.SKIP_NON_CRITICAL:
            self.telemetry.logger.info("budget.skip_non_critical")
        return False

    def _budget_should_skip_non_critical(self) -> bool:
        return bool(self._budget) and self._budget.should_skip_non_critical()

    def _budget_should_force_compress(self) -> bool:
        return bool(self._budget) and self._budget.should_force_compress()

    def _record_llm_spend(
        self, prompt_tokens: int, output_text: str, tool_calls: list[ToolCall]
    ) -> None:
        """Charge one LLM call (prompt + generated text/tool args) to the budget."""
        if not self._budget or not self._llm_client:
            return
        generated = self._llm_client.count_tokens([Message(role="assistant", content=output_text)])
        generated += sum(
            self._llm_client.count_tokens(
                [Message(role="assistant", content=f"{tc.name} {tc.arguments}")]
            )
            for tc in tool_calls
        )
        self._budget.record_tokens(prompt_tokens + generated)

    def _recover_primary_client(self) -> None:
        """Return to the primary model after a failure fallback (not after a budget downgrade)."""
        if self._budget_downgraded:
            return
        if self._llm_client is not self._primary_llm_client:
            self._llm_client = self._primary_llm_client

    def _client_for_turn(self) -> ILLMClient:
        """Pick the LLM client for the current turn (P2-4 scenario routing).

        After a tool result, the next turn is "read the observation and decide
        the next step" — the cheapest, most latency-sensitive turn. Route it to
        the ``fast`` scenario when that profile is actually configured (has an
        api_key); otherwise keep the current client unchanged. Never route
        away from a budget downgrade or a failure fallback — those choices are
        made by the budget/error paths.

        A fast turn that answers instead of calling a tool is discarded by the
        main loop, which then sets ``_fast_answer_retry``: the deliverable must
        be written by the primary model, so that turn is forced back to it.
        """
        retry_with_primary, self._fast_answer_retry = self._fast_answer_retry, False
        if (
            retry_with_primary
            or self._model_router is None
            or self._budget_downgraded
            or self._llm_client is not self._primary_llm_client
        ):
            return self._llm_client
        last_is_tool = bool(self._state.messages) and self._state.messages[-1].role == "tool"
        if not last_is_tool:
            return self._llm_client
        fast = self._model_router.get_client_for_scenario("fast")
        if fast is None or fast is self._llm_client:
            return self._llm_client
        return fast

    # ── Error recovery (ErrorKind based) ────────────────────────────────

    async def _recover_from_error(
        self, error: Exception, *, max_tokens: int, turn_start: float
    ) -> AsyncGenerator[AgentEvent, None]:
        """Map an exception to a recovery path (CONTINUE SITES 6-8) or termination."""
        classification = classify_error(error)
        kind = classification.kind

        # NON_RETRIABLE: terminate session
        if kind == ErrorKind.NON_RETRIABLE:
            self._state.status = AgentState.ERROR
            self._state.last_error_type = type(error).__name__
            yield StateChangeEvent(old="running", new="error", reason=f"non_retriable: {error}")
            yield FinalResponseEvent(
                text=f'LLM 网关拒绝请求（{type(error).__name__}: {str(error)[:240]}）。'
                     f'会话已终止，请检查模型/参数配置或更换网关后输入"继续"重试。'
            )
            self._emit_turn_end(turn_start)
            return

        # CONTINUE SITE 6: CONTEXT_TOO_LONG — compress and retry
        if kind == ErrorKind.CONTEXT_TOO_LONG:
            if self._state.has_attempted_reactive_compact:
                self._state.messages = self._emergency_snip(self._state.messages)
                self._state.has_attempted_reactive_compact = False
            elif self._compression_pipeline:
                result = await self._compression_pipeline.compact(
                    self._state.messages, max_tokens, reason="reactive"
                )
                self._state.messages = result.messages
                self._state.has_attempted_reactive_compact = True
            else:
                self._state.messages = self._reactive_compact(self._state.messages)
                self._state.has_attempted_reactive_compact = True

            self._state.consecutive_errors += 1
            yield ErrorEvent(
                error_type="context_too_long",
                turn=self._state.turn_number,
                action="compact",
            )
            self._emit_turn_end(turn_start)
            return

        # CONTINUE SITE 7: RATE_LIMITED — switch to the fallback model, or
        # back off once (a fallback switch needs no additional sleep).
        if kind == ErrorKind.RATE_LIMITED:
            fallback_profile = self.settings.llm.get_fallback()
            if fallback_profile:
                self._llm_client = LLMClientFactory.create(fallback_profile)
                yield ErrorEvent(
                    error_type="rate_limited",
                    turn=self._state.turn_number,
                    action="fallback",
                    detail=f"Switched to fallback model: {fallback_profile.name}",
                )
            else:
                self._state.consecutive_errors += 1
                await asyncio.sleep(min(2 ** self._state.consecutive_errors, 30))
                yield ErrorEvent(
                    error_type="rate_limited",
                    turn=self._state.turn_number,
                    action="backoff",
                )
            self._emit_turn_end(turn_start)
            return

        # CONTINUE SITE 8: RETRIABLE — give up after too many, else backoff + retry
        if self._state.check_max_errors():
            self._state.status = AgentState.ERROR
            self._state.last_error_type = type(error).__name__
            yield StateChangeEvent(
                old="running", new="error", reason=f"max_consecutive_errors: {error}"
            )
            yield FinalResponseEvent(
                text=f'连续错误次数过多，会话已终止（{type(error).__name__}: {error}）。'
                     f'您可以输入"继续"让我重试。'
            )
            self._emit_turn_end(turn_start)
            return

        self._state.consecutive_errors += 1
        yield ErrorEvent(
            error_type="retriable",
            turn=self._state.turn_number,
            action="retry",
            detail=str(error),
        )
        await asyncio.sleep(min(2 ** self._state.consecutive_errors, 30))
        self._emit_turn_end(turn_start)

    # ── Multi-agent ─────────────────────────────────────────────────────

    async def run_multi_agent(self, task: str) -> str:
        """Execute task using multi-agent coordination."""
        if not self._coordinator:
            return "Multi-agent coordination not enabled"

        subtasks = await self._coordinator.decompose(task)
        results = await self._coordinator.execute_parallel(
            subtasks,
            sub_agent_factory=self._create_sub_agent,
        )
        return await self._coordinator.synthesize(results, task)

    def _create_sub_agent(self, role: str) -> SubAgent:
        """Factory for creating sub-agents."""
        config = SubAgentConfig(
            role=role,
            model=self.settings.llm.model,
            provider=self.settings.llm.provider,
        )
        return SubAgent(config)

    # ── Small helpers ───────────────────────────────────────────────────

    def _build_system_prompt(self, user_input: str, memory_context: str) -> str:
        tz = ZoneInfo("Asia/Shanghai")
        now = datetime.now(tz)
        current_time = now.strftime("%Y-%m-%d %H:%M:%S %Z")

        system_content = (
            "You are Dawu Agent, an enterprise data analysis assistant. "
            f"The current date and time is {current_time} ({now:%A}). "
            "When the user mentions time-related words (today, yesterday, this week, etc.) "
            "and you need to search, always pass the appropriate time filter parameter. "
            "Chart output contract: only when the user explicitly asks to display data "
            "with a chart/visualization, include a fenced ```echarts code block in your "
            "Markdown answer whose body is a strict JSON ECharts option (no comments, no "
            "JavaScript functions/formatters, no trailing commas). Example: "
            '```echarts\n{"title":{"text":"..."},"tooltip":{"trigger":"axis"},'
            '"xAxis":{"type":"category","data":["A","B"]},"yAxis":{"type":"value"},'
            '"series":[{"name":"...","type":"bar","data":[1,2]}]}\n``` '
            "Use only real values from tool results, and do not emit echarts blocks for "
            "ordinary answers. "
            "Database access rule: external data sources may only be reached through the "
            "registered data tools (list_sources / db_connect / survey_datasource / "
            "run_readonly_sql / data_plan_and_execute / cross_source_query); never connect "
            "to a database from python_execute (pymysql, sqlalchemy, sqlite3, duckdb, etc.). "
            "Data query workflow (follow this order to keep turns low): "
            "(1) list_sources(keyword=...) returns a compact catalog digest (tables + comments "
            "+ core columns) — use it and search_catalog/describe_table to pick target tables; "
            "do NOT run SELECT ... FROM information_schema or sqlite_master to discover tables. "
            "(2) Write as few SQL statements as possible: merge multiple metrics over the same "
            "table set into ONE query using CTEs (WITH ... SELECT ...) or conditional "
            "aggregation (SUM(CASE WHEN ... END)); when you do need independent queries that "
            "share no dependency, issue them in the SAME tool-call turn (parallel read-only "
            "tools) instead of one per turn. "
            "(3) If a query fails with 'table ... not found', the error lists the closest "
            "archived table names — fix the name from that hint instead of exploring. "
            "(4) For cross-source joins, prefer data_plan_and_execute / cross_source_query "
            "with confirmed relationships instead of hand-writing cross-database SQL; check "
            "search_knowledge for entity-mapping / code-mapping notes before guessing keys. "
            "Deliverable rule: when the user asks for a report/analysis deliverable, make the "
            "final chat answer a user-facing Markdown summary (key points + KPI table + "
            "echarts fenced charts from real values) AND produce a self-contained HTML report "
            "with report_generate(format=\"html\") under reports/; keep SQL/table lineage in a "
            "collapsed provenance section at the end of the report instead of leading with it. "
            "To keep the report turn fast, emit numbers in kpi/table sections and pass chart "
            "sections as compact data={categories, series:[{name, values}]} (the server styles "
            "the chart); keep text sections to a few conclusion bullets."
        )
        # When a skill's triggers match, put the skill-priority constraint at
        # the very top of the system prompt (pairs with the registry's hard
        # removal of web-search tools from the tool list).
        skill_priority_block = context_ops.build_skill_priority_block(
            self._tool_registry, user_input
        )
        if skill_priority_block:
            system_content = f"{skill_priority_block}\n\n{system_content}"
        if memory_context:
            system_content += f"\n\n{memory_context}"
        return system_content

    def _log_skill_priority_event(self) -> None:
        """Log the most recent web-search suppression event (consume mode)."""
        try:
            ev = self._tool_registry.consume_last_web_search_suppression()
            if ev:
                self.telemetry.logger.info(
                    "tools.skill_priority_suppressed_web_search",
                    matched_skills=ev.get("matched_skills", []),
                    suppressed_tools=ev.get("suppressed_tools", []),
                )
        except Exception:
            # telemetry must never block the main flow
            pass

    def _spawn_dspy_observation(self, user_input: str, tools: list[dict[str, Any]]) -> None:
        """Fire-and-forget DSPy decision trace (opt-in via agent.dspy_observe)."""
        try:
            task = asyncio.create_task(self._dspy_observe_decision(user_input, tools))
            self._dspy_pending_tasks.add(task)
            task.add_done_callback(self._dspy_pending_tasks.discard)
        except Exception as dspy_err:
            self.telemetry.logger.warning("dspy.observe_skipped", error=str(dspy_err))

    def _record_turn_llm_metrics(
        self,
        *,
        llm_ms: int,
        ttft_ms: int,
        prompt_tokens: int,
        cached_tokens: int,
        output_tokens: int,
    ) -> None:
        """Accumulate one LLM call's latency/token numbers into the current turn."""
        metrics = self._turn_metrics
        if not metrics:
            return
        metrics["llm_ms"] = int(metrics.get("llm_ms", 0)) + int(llm_ms)
        metrics["ttft_ms"] = int(metrics.get("ttft_ms", 0)) + int(ttft_ms)
        metrics["prompt_tokens"] = int(metrics.get("prompt_tokens", 0)) + int(prompt_tokens)
        metrics["cached_tokens"] = int(metrics.get("cached_tokens", 0)) + int(cached_tokens)
        metrics["output_tokens"] = int(metrics.get("output_tokens", 0)) + int(output_tokens)

    async def _run_parallel_tools(
        self,
        indices: list[int],
        tool_calls: list[ToolCall],
        user_input: str,
        results_by_idx: list[tuple[ToolResult, bool] | None],
        tool_ms_by_idx: list[int],
    ) -> None:
        """Run ALLOW + READ_ONLY tool calls concurrently, preserving per-call timings.

        Concurrency is capped by ``tools.max_concurrent_tools`` so a model that
        issues many read-only calls in one turn cannot fan out without bound.
        """
        limit = max(1, int(self.settings.tools.max_concurrent_tools or 1))
        semaphore = asyncio.Semaphore(limit)

        async def _timed(member: ToolCall) -> tuple[ToolResult, int]:
            async with semaphore:
                started = time.perf_counter()
                res = await self._run_approved_tool(member, user_input, None)
                return res, int((time.perf_counter() - started) * 1000)

        started_batch = time.perf_counter()
        coros = [_timed(tool_calls[i]) for i in indices]
        gathered = await asyncio.gather(*coros, return_exceptions=True)
        self._record_turn_tool_ms(int((time.perf_counter() - started_batch) * 1000))
        for i, item in zip(indices, gathered, strict=False):
            if isinstance(item, Exception):
                results_by_idx[i] = (
                    ToolResult.error(f"Tool execution failed: {item}"),
                    False,
                )
                continue
            res, elapsed_ms = item
            results_by_idx[i] = (res, False)
            tool_ms_by_idx[i] = elapsed_ms

    def _record_turn_tool_ms(self, elapsed_ms: int) -> None:
        """Accumulate tool execution wall time into the current turn."""
        if not self._turn_metrics:
            return
        self._turn_metrics["tool_ms"] = (
            int(self._turn_metrics.get("tool_ms", 0)) + int(elapsed_ms)
        )

    def _emit_turn_end(self, turn_start: float) -> None:
        """Emit turn end event (with latency/token breakdown) and reset flags."""
        elapsed = time.monotonic() - turn_start
        m = self._turn_metrics or {}
        event = TurnEndEvent(
            turn=self._state.turn_number,
            duration=elapsed,
            llm_ms=int(m.get("llm_ms", 0)),
            ttft_ms=int(m.get("ttft_ms", 0)),
            tool_ms=int(m.get("tool_ms", 0)),
            prompt_tokens=int(m.get("prompt_tokens", 0)),
            cached_tokens=int(m.get("cached_tokens", 0)),
            output_tokens=int(m.get("output_tokens", 0)),
        )
        if self._session_log:
            self._session_log.append(event)
        self._turn_metrics = {}

    def _reactive_compact(self, messages: list[Message]) -> list[Message]:
        """Reactive compaction: remove oldest non-system messages."""
        if len(messages) <= 4:
            return messages
        system_msgs = [m for m in messages if m.role == "system"]
        other_msgs = [m for m in messages if m.role != "system"]
        return [*system_msgs, *other_msgs[-6:]]

    def _emergency_snip(self, messages: list[Message]) -> list[Message]:
        """Emergency snip: aggressive truncation."""
        system_msgs = [m for m in messages if m.role == "system"]
        other_msgs = [m for m in messages if m.role != "system"]
        return [*system_msgs, *other_msgs[-4:]]

    async def _wait_for_resume(self) -> None:
        """Wait for external resume signal."""
        while self._state.pause_requested:
            await asyncio.sleep(0.1)

    @property
    def state(self) -> AgentState:
        return self._state.status

    # ── DSPy observe hook ───────────────────────────────────────────────

    async def _dspy_decide_action(self, user_input: str, tools: list[dict[str, Any]]) -> Any:
        """Ask the DSPy reasoner what action it *would* take (observation only).

        Tool schemas are condensed to name + short description + parameter
        names (full schemas are 3-5KB each), sorted by name for cache
        stability.  Decision rules are generic — no domain tool names.
        """
        history_text = context_ops.format_messages_for_dspy(self._state.messages)
        compact_tools: list[dict[str, Any]] = []
        for t in tools or []:
            fn = t.get("function", t)
            params = fn.get("parameters", {})
            compact_tools.append({
                "name": fn.get("name", ""),
                "description": (fn.get("description") or "")[:200],
                "parameters": list(params.get("properties", {}).keys()),
            })
        compact_tools.sort(key=lambda x: str(x.get("name", "")))
        tools_desc = json.dumps(compact_tools, ensure_ascii=False)

        memory_context = ""
        if self._memory_manager and not self._budget_should_skip_non_critical():
            memories = await self._memory_manager.get_relevant_memories(
                messages=self._state.messages, current_task=user_input,
            )
            memory_context = self._memory_manager.format_for_context(memories)

        decision_rules = (
            "DECISION RULES (highest priority):\n"
            "1. Prefer a registered skill/tool whose description matches the task "
            "over generic web search.\n"
            "2. If a previous tool result said 'does not accept parameter(s): [X]', "
            "do NOT retry with the same parameter names; use the 'Allowed' list.\n"
            "3. If a tool returned candidates / suggestions, use them instead of guessing.\n"
            "4. When the data is sufficient, set action='respond' and answer clearly.\n"
        )
        augmented_query = f"{decision_rules}\n\nUSER QUERY: {user_input}"

        tz = ZoneInfo("Asia/Shanghai")
        current_time = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %Z")
        return self._agent_reasoner(
            conversation_history=history_text,
            user_query=augmented_query,
            available_tools=tools_desc,
            current_time=current_time,
            memory_context=memory_context,
        )

    async def _dspy_observe_decision(self, user_input: str, tools: list[dict[str, Any]]) -> None:
        """Record what DSPy would have decided; never blocks or raises."""
        start = time.time()
        try:
            decision = await self._dspy_decide_action(user_input, tools)
            duration_ms = int((time.time() - start) * 1000)
            action = (
                decision.action.lower().strip()
                if getattr(decision, "action", None)
                else "unknown"
            )
            self.telemetry.logger.info(
                "dspy.observed_decision",
                action=action,
                tool_name=getattr(decision, "tool_name", None),
                duration_ms=duration_ms,
                has_reasoning=bool(getattr(decision, "reasoning", None)),
            )
        except Exception as e:
            self.telemetry.logger.warning(
                "dspy.observe_failed",
                error=str(e),
                duration_ms=int((time.time() - start) * 1000),
            )
