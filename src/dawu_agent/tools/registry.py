"""Tool registry with lazy loading, partitioning, and result truncation."""

from __future__ import annotations

import json
from typing import Any

from dawu_agent.tools.base import Tool, ToolResult


class ToolRegistry:
    """Central registry for tool management and execution.

    Features:
    - Dynamic registration/deregistration
    - Lazy loading for LLM context (send only relevant tools)
    - Deterministic tool ordering (protects prompt-cache prefixes)
    - Result truncation for large outputs
    """

    # Web search tool names that should be hidden from the LLM when a
    # skill's trigger keywords match the user query. Keeping this as a
    # class-level constant makes the policy easy to audit and extend
    # (e.g. add `duckduckgo_search` later).
    _WEB_SEARCH_TOOLS: frozenset[str] = frozenset({
        "bing_search",
        "baidu_search",
        "tavily_search",
    })

    def __init__(self, max_concurrent: int = 5, max_result_chars: int = 8000) -> None:
        self._tools: dict[str, Tool] = {}
        self._core_tools: set[str] = set()
        self._max_concurrent = max_concurrent
        self._max_result_chars = max_result_chars
        self._recently_used: list[str] = []
        # Per-tool trigger keywords (used to force-include a tool when the user
        # prompt contains any of its declared triggers, regardless of how LLM
        # would otherwise bias the selection).
        self._triggers: dict[str, set[str]] = {}
        # Side-channel: when `get_for_llm` suppresses web search tools
        # because a skill's triggers matched, stash the details here so the
        # agent can read & log it via its own telemetry. Keyed by nothing
        # (overwritten on each call — only the most recent call is of
        # interest for the current turn).
        self._last_web_search_suppression: dict | None = None

    def register(self, tool: Tool, core: bool = False) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool
        if core:
            self._core_tools.add(tool.name)

    def register_triggers(self, tool_name: str, triggers: list[str]) -> None:
        """Register a set of trigger keywords for context-aware tool selection."""
        if not triggers:
            return
        self._triggers.setdefault(tool_name, set()).update(t.strip() for t in triggers if t.strip())

    def unregister(self, name: str) -> None:
        """Unregister a tool."""
        self._tools.pop(name, None)
        self._core_tools.discard(name)

    def get(self, name: str) -> Tool | None:
        """Get tool by name."""
        return self._tools.get(name)

    def list_all(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def get_for_llm(
        self,
        context_hint: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Get tool definitions for LLM context.

        Strategy:
        1. Always include core tools
        2. Include recently used tools
        3. If context_hint provided, include relevant tools by keyword matching
           and by registered skill triggers
        4. **Skill-priority hard rule**: if any registered skill's trigger
           keywords hit the user prompt, the web search tools are *removed*
           from the visible tool list so the LLM cannot fall back to public
           search for closed-domain questions.
        5. Respect limit

        Ordering is the registration order (``dict`` insertion order), never
        usage frequency: a stable tool list keeps the serialized prompt prefix
        byte-identical across turns and restarts, which is what allows
        provider-side prompt caching to hit.
        """
        selected = set(self._core_tools)

        # Add recently used
        selected.update(self._recently_used[-5:])

        # Context-based selection
        skill_triggers_hit: set[str] = set()
        if context_hint:
            hint_lower = context_hint.lower()
            for name, tool in self._tools.items():
                desc_lower = tool.description.lower()
                if any(keyword in hint_lower for keyword in desc_lower.split()[:10]):
                    selected.add(name)

            # Trigger-based force-include (used by Skill tools). If the user
            # prompt contains any trigger word registered for a tool, that
            # tool is always made available to the LLM, bypassing heuristics.
            for name, triggers in self._triggers.items():
                if any(t and t in context_hint for t in triggers):
                    selected.add(name)
                    skill_triggers_hit.add(name)

        # Skill-priority hard rule (see docstring).  Stash the suppression
        # event on `self` so the agent can log it via
        # `consume_last_web_search_suppression()` (registry stays
        # telemetry-agnostic).
        if skill_triggers_hit:
            suppressed = selected & self._WEB_SEARCH_TOOLS
            if suppressed:
                selected -= self._WEB_SEARCH_TOOLS
                self._last_web_search_suppression = {
                    "matched_skills": sorted(skill_triggers_hit),
                    "suppressed_tools": sorted(suppressed),
                }
            else:
                self._last_web_search_suppression = None
        else:
            self._last_web_search_suppression = None

        # Registration order is stable across turns and processes.
        limited = [name for name in self._tools if name in selected][:limit]

        return [self._tools[name].to_llm_definition() for name in limited]

    def skill_triggers_match(self, context_hint: str) -> set[str]:
        """Return the set of skill tool names whose triggers match `context_hint`.

        Public helper so other layers (e.g. agent's system-prompt builder)
        can ask the same question and add belt-and-suspenders instructions.
        Returns an empty set if no skill matched.
        """
        if not context_hint:
            return set()
        return {
            name
            for name, triggers in self._triggers.items()
            if any(t and t in context_hint for t in triggers)
        }

    def consume_last_web_search_suppression(self) -> dict | None:
        """Return and clear the most recent web-search suppression event.

        The agent calls this after `get_for_llm` to log via its own
        telemetry. Returns None if no suppression happened on the last call.
        This is a "consume" pattern so the same event isn't logged twice.
        """
        ev = self._last_web_search_suppression
        self._last_web_search_suppression = None
        return ev

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a single tool."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult.error(f"Tool '{name}' not found")

        # Track usage
        self._recently_used.append(name)
        if len(self._recently_used) > 20:
            del self._recently_used[:-20]

        try:
            result = await tool.execute(arguments)
            # String results are truncated in place so every consumer sees a
            # bounded payload. Structured (dict/list) results keep their type;
            # callers that need text use `render_result`, which truncates too.
            if isinstance(result.data, str) and len(result.data) > self._max_result_chars:
                result = self._truncate_result(result)
            return result
        except Exception as e:
            return ToolResult.error(f"Tool execution failed: {e}")

    def render_result(self, result: ToolResult, max_chars: int | None = None) -> str:
        """Render a tool result as bounded text for the LLM / event stream.

        dict/list data is JSON-serialized (never Python repr). Oversized dict
        payloads are slimmed field-by-field first (long ``preview`` /
        ``summary`` / ``sql`` strings) so the JSON stays parseable and keeps
        its scalar metadata (row_count / run_id / csv_path ...); only if that
        is not enough is the text head+tail truncated.
        """
        if isinstance(result.data, str):
            text = result.data
        elif result.data is None:
            text = result.error or ""
        else:
            text = json.dumps(result.data, ensure_ascii=False, default=str)
        limit = max_chars or self._max_result_chars
        if len(text) <= limit:
            return text

        if isinstance(result.data, dict):
            slimmed = self._slim_dict(result.data, limit)
            if slimmed is not None:
                return json.dumps(slimmed, ensure_ascii=False, default=str)

        head_len = int(limit * 0.4)
        tail_len = int(limit * 0.4)
        omitted = len(text) - head_len - tail_len
        return f"{text[:head_len]}\n... [Omitted {omitted} characters] ...\n{text[-tail_len:]}"

    # 字段级精简的候选键：只截这些“长文本”字段，元数据原样保留。
    _SLIM_KEYS = ("preview", "summary", "sql", "content", "text", "output")

    @classmethod
    def _slim_dict(cls, data: dict[str, Any], limit: int) -> dict[str, Any] | None:
        """Shrink long string fields until the JSON fits ``limit`` (or give up)."""
        slim = dict(data)
        # 逐个候选键按比例缩减，保留头部关键信息。
        for key in cls._SLIM_KEYS:
            value = slim.get(key)
            if not isinstance(value, str) or len(value) < 200:
                continue
            for cap in (2000, 1200, 800, 500, 300, 160):
                if len(value) <= cap:
                    break
                keep = cap - 30
                value = value[:keep] + f"\n... [trimmed {len(value) - keep} chars]"
            slim[key] = value

        text = json.dumps(slim, ensure_ascii=False, default=str)
        if len(text) <= limit:
            return slim

        # 仍超限：继续压缩 preview/summary，并要求尽量落在 limit 内。
        for cap in (600, 300, 150, 80):
            for key in ("preview", "summary"):
                value = slim.get(key)
                if isinstance(value, str) and len(value) > cap:
                    slim[key] = value[: cap - 15] + "…[trimmed]"
            text = json.dumps(slim, ensure_ascii=False, default=str)
            if len(text) <= limit:
                return slim

        # 最后裁减大列表字段（如 rows）：保留头部若干条并标注省略数量。
        for key, value in list(slim.items()):
            if isinstance(value, list) and len(value) > 3:
                keep = 1
                while keep < len(value):
                    trimmed = value[:keep]
                    slim[key] = trimmed
                    text = json.dumps(slim, ensure_ascii=False, default=str)
                    if len(text) <= limit:
                        return slim
                    keep = keep * 2 + 1
                slim[key] = []
                text = json.dumps(slim, ensure_ascii=False, default=str)
                if len(text) <= limit:
                    return slim
        return None

    def _truncate_result(self, result: ToolResult) -> ToolResult:
        """Truncate long string results: keep head + tail, summarize middle."""
        text = result.data
        max_chars = self._max_result_chars

        head_len = int(max_chars * 0.4)
        tail_len = int(max_chars * 0.4)

        head = text[:head_len]
        tail = text[-tail_len:]
        omitted = len(text) - head_len - tail_len

        summary = f"\n... [Omitted {omitted} characters] ...\n"

        truncated_data = head + summary + tail

        return ToolResult(
            success=result.success,
            data=truncated_data,
            error=result.error,
            truncated=True,
            truncated_info={
                "original_length": len(text),
                "truncated_length": len(truncated_data),
                "omitted": omitted,
            },
        )
