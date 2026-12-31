"""Four-level compression pipeline for context management.

Pipeline order (cheapest first, each level only runs if the previous one did
not free enough tokens):

    1. Mask        — head+tail masking of oversized tool results (~0ms, reversible)
    2. Snip        — drop oldest non-system messages, inject a short digest
    3. Collapse    — fold a long run of plain user/assistant text into one digest
    4. Autocompact — LLM-written semantic summary of the older history

Every strategy is async so the pipeline never blocks the agent's event loop
with a synchronous LLM call.  Injected digests use the ``user`` role: a
``system`` message in the middle of a conversation breaks the tool-call /
tool-result pairing rules of strict OpenAI-compatible gateways.

Threshold: 60-70% (default 65%), not 85% — see references/05-phase-context.md.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dawu_agent.llm.base import ILLMClient, Message


@dataclass
class CompressionRequest:
    """Request to compress message history."""

    messages: list[Message]
    token_budget: int
    current_tokens: int
    reason: str = ""


@dataclass
class CompressionResult:
    """Result of compression operation."""

    messages: list[Message]
    tokens_freed: int
    level_used: int
    recovery_hints: list[str] = field(default_factory=list)


class CompactionLedger:
    """Append-only ledger recording each compression operation.

    Each entry contains: timestamp, level_used, tokens_freed, reason,
    strategy_name.  Used for debugging compression behavior and auditing
    context loss.
    """

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []

    def record(self, level: int, tokens_freed: int, reason: str, strategy_name: str) -> None:
        self._entries.append({
            "timestamp": time.monotonic(),
            "level": level,
            "tokens_freed": tokens_freed,
            "reason": reason,
            "strategy": strategy_name,
        })

    @property
    def entries(self) -> list[dict[str, Any]]:
        return list(self._entries)

    def total_freed(self) -> int:
        return sum(e["tokens_freed"] for e in self._entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_compressions": len(self._entries),
            "total_tokens_freed": self.total_freed(),
            "entries": list(self._entries),
        }


def _digest(text: str, heading: str) -> Message:
    """Build a digest message injected in place of removed history."""
    return Message(role="user", content=f"── {heading} ──\n{text}")


# Sentinel inside masked tool results; its presence means "already masked".
_MASK_SENTINEL = "\n... [中间 {omitted} 字符已遮蔽 (Mask)] ...\n"
_MASK_SENTINEL_MARK = "字符已遮蔽 (Mask)]"


class CompressionStrategy:
    """Base class for compression strategies."""

    level: int = 0

    async def compress(self, request: CompressionRequest) -> CompressionResult | None:
        """Attempt to compress. Return None if cannot handle."""
        raise NotImplementedError


class MaskStrategy(CompressionStrategy):
    """Level 1: Mask long tool results by keeping head+tail.

    This is the FIRST and cheapest strategy — ~0ms, 0 API calls.
    Tool outputs are the primary source of context growth. Masking
    preserves head+tail (decision-relevant parts) and replaces the
    middle with a sentinel; a result that already carries the sentinel is
    never masked again.  Only the view is changed — the original text is
    still in the session log.
    """

    level = 1

    def __init__(
        self,
        token_counter: Callable[[list[Message]], int],
        threshold: int = 4000,
        head_tokens: int = 1500,
        tail_tokens: int = 500,
    ) -> None:
        self.token_counter = token_counter
        self.threshold = threshold
        self.head_tokens = head_tokens
        self.tail_tokens = tail_tokens

    async def compress(self, request: CompressionRequest) -> CompressionResult | None:
        messages = list(request.messages)
        freed = 0

        for i, msg in enumerate(messages):
            if msg.role != "tool":
                continue
            # Already-masked results carry the sentinel below; skip them.
            if _MASK_SENTINEL_MARK in (msg.content or ""):
                continue

            msg_tokens = self.token_counter([msg])
            if msg_tokens <= self.threshold:
                continue

            content = msg.content or ""
            # Head/tail sizes in tokens, converted to characters, and capped
            # as fractions of the content so at least ~40% is always masked
            # even when a message is only slightly over the threshold.
            ratio = len(content) / max(msg_tokens, 1)
            head_len = min(int(self.head_tokens * ratio), int(len(content) * 0.4))
            tail_len = min(int(self.tail_tokens * ratio), int(len(content) * 0.2))

            head = content[:head_len]
            tail = content[-tail_len:] if tail_len > 0 else ""
            omitted = len(content) - head_len - tail_len

            if omitted <= 0:
                continue

            new_content = head + _MASK_SENTINEL.format(omitted=omitted) + tail

            messages[i] = Message(
                role=msg.role,
                content=new_content,
                name=msg.name,
                tool_calls=msg.tool_calls,
                tool_call_id=msg.tool_call_id,
            )
            freed += omitted // 4  # Rough token estimate

        if freed == 0:
            return None

        return CompressionResult(
            messages=messages,
            tokens_freed=freed,
            level_used=self.level,
            recovery_hints=["tool_outputs_masked"],
        )


class SnipStrategy(CompressionStrategy):
    """Level 2: Remove the oldest non-system messages, injecting a digest.

    System messages (the prompt) are never removed.  At least the four most
    recent messages are kept so the current tool-call / result pair stays
    intact for the model.
    """

    level = 2

    _MIN_HISTORY = 10
    _MIN_SNIP = 5
    _KEEP_RECENT = 4

    def __init__(self, token_counter: Callable[[list[Message]], int]) -> None:
        self.token_counter = token_counter

    async def compress(self, request: CompressionRequest) -> CompressionResult | None:
        system_msgs = [m for m in request.messages if m.role == "system"]
        others = [m for m in request.messages if m.role != "system"]
        target_free = request.current_tokens - request.token_budget

        if len(others) < self._MIN_HISTORY:
            return None

        # Accumulate from oldest to find what to snip
        accumulated = 0
        snip_count = 0
        for msg in others:
            if accumulated >= target_free:
                break
            accumulated += self.token_counter([msg])
            snip_count += 1

        snip_count = min(snip_count, len(others) - self._KEEP_RECENT)
        if snip_count < self._MIN_SNIP:
            return None

        oldest_block = others[:snip_count]
        remainder = others[snip_count:]

        summary_parts = []
        for msg in oldest_block:
            preview = msg.content[:80].replace("\n", " ")
            summary_parts.append(f"[{msg.role}] {preview}...")
        digest = _digest(
            f"已跳过 {snip_count} 条历史消息，摘要如下：\n" + "\n".join(summary_parts),
            "上下文已剪断（Snip）",
        )

        return CompressionResult(
            messages=[*system_msgs, digest, *remainder],
            tokens_freed=accumulated,
            level_used=self.level,
            recovery_hints=["recent_files", "active_plan"],
        )


class CollapseStrategy(CompressionStrategy):
    """Level 3: Fold a long run of non-critical messages into one digest.

    Critical messages (system, assistant tool_calls, tool results) are kept
    verbatim so the tool-call pairing rules still hold.
    """

    level = 3

    def __init__(self, token_counter: Callable[[list[Message]], int]) -> None:
        self.token_counter = token_counter
        self.collapse_window = 20

    async def compress(self, request: CompressionRequest) -> CompressionResult | None:
        messages = request.messages

        if len(messages) < self.collapse_window:
            return None

        # Find collapsible span (non-critical messages)
        collapsible_start = None
        collapsible_end = None

        for i, msg in enumerate(messages):
            is_critical = (
                msg.role == "system"
                or (msg.role == "assistant" and msg.tool_calls)
                or msg.role == "tool"
            )
            if not is_critical:
                if collapsible_start is None:
                    collapsible_start = i
                collapsible_end = i
            else:
                if collapsible_start is not None and (collapsible_end - collapsible_start) >= 10:
                    break
                collapsible_start = None

        if collapsible_start is None or collapsible_end is None:
            return None

        span = messages[collapsible_start : collapsible_end + 1]
        if len(span) < 10:
            return None

        # Generate template summary (no LLM call)
        summary_parts = []
        total_tokens = 0
        for msg in span:
            tokens = self.token_counter([msg])
            total_tokens += tokens
            preview = msg.content[:200].replace("\n", " ")
            summary_parts.append(f"[{msg.role}] {preview}... ({tokens} tokens)")

        collapsed_msg = _digest(
            f"已折叠 {len(span)} 条消息，原共 {total_tokens} tokens：\n" + "\n".join(summary_parts),
            "折叠上下文（Collapse）",
        )

        result_messages = (
            messages[:collapsible_start]
            + [collapsed_msg]
            + messages[collapsible_end + 1 :]
        )

        freed = total_tokens - self.token_counter([collapsed_msg])

        return CompressionResult(
            messages=result_messages,
            tokens_freed=max(0, freed),
            level_used=self.level,
            recovery_hints=["collapsed_conversation_history"],
        )


class AutocompactStrategy(CompressionStrategy):
    """Level 4: LLM-based semantic summarization (DSPy-enhanced)."""

    level = 4
    _KEEP_RECENT = 10

    _COMPACT_PROMPT = """请对以下对话历史进行结构化摘要，保留关键信息：
1. 用户的核心目标（当前任务是什么）
2. 已完成的步骤（按顺序列出）
3. 关键决策点（触发了哪些工具，为什么要触发）
4. 未解决的问题/待处理的任务
5. 当前工作的文件清单
6. 正在使用的工具上下文

格式：简洁，使用要点列表。不要包含无关的闲聊内容。

历史消息：
"""

    def __init__(
        self,
        llm_client: ILLMClient,
        token_counter: Callable[[list[Message]], int],
    ) -> None:
        self.llm_client = llm_client
        self.token_counter = token_counter
        self._compression_module: Any = None
        # Try to load DSPy CompressionModule
        try:
            from dawu_agent.dspy_integration.modules import CompressionModule
            self._compression_module = CompressionModule()
        except Exception:
            self._compression_module = None

    async def _summarize(self, history_text: str, current_task: str) -> str:
        """Produce a summary; DSPy module first, plain chat as fallback."""
        if self._compression_module is not None:
            try:
                # DSPy modules are synchronous and may block for seconds — run
                # them off the event loop instead of freezing the agent.
                result = await asyncio.to_thread(
                    lambda: self._compression_module(
                        conversation_history=history_text,
                        current_task=current_task,
                    )
                )
                summary = getattr(result, "summary", "")
                if summary:
                    return str(summary)
            except Exception:
                pass

        response = await self.llm_client.chat(
            messages=[Message(role="user", content=self._COMPACT_PROMPT + history_text)]
        )
        return response.content

    async def compress(self, request: CompressionRequest) -> CompressionResult | None:
        messages = request.messages
        target_free = request.current_tokens - request.token_budget

        # Find compression range from tail to head
        accumulated = 0
        compression_start = 0
        for i in range(len(messages) - 1, -1, -1):
            accumulated += self.token_counter([messages[i]])
            if accumulated >= target_free:
                compression_start = i
                break

        # Keep the most recent messages uncompressed
        if len(messages) - compression_start < self._KEEP_RECENT:
            compression_start = max(0, len(messages) - self._KEEP_RECENT)

        if compression_start == 0:
            return None

        historical = messages[:compression_start]
        recent = messages[compression_start:]

        history_text = "\n".join(f"[{m.role}] {m.content[:500]}" for m in historical)
        try:
            summary = await self._summarize(history_text, request.reason or "ongoing analysis")
        except Exception:
            return None
        if not summary:
            return None

        recovery_message = _digest(
            "以下历史已被压缩为摘要，但关键状态已保留：\n\n"
            f"{summary}\n\n"
            "── 恢复指令 ──\n"
            "1. 继续执行未完成的任务\n"
            "2. 必要时重新读取当前工作文件\n"
            "3. 正在使用的工具上下文已在前置消息中恢复",
            "上下文压缩点（Autocompact）",
        )

        # 保留 system 提示词：Autocompact 曾把历史中的 system 消息一并丢弃，
        # 导致压缩后模型失去安全/行为约束；这里把原 system 消息置回摘要之前。
        system_msgs = [m for m in messages if m.role == "system"]
        recent_non_system = [m for m in recent if m.role != "system"]
        result_messages = [*system_msgs, recovery_message, *recent_non_system]
        historical_tokens = self.token_counter(historical)
        summary_tokens = self.token_counter([*system_msgs, recovery_message])
        freed = historical_tokens - summary_tokens

        return CompressionResult(
            messages=result_messages,
            tokens_freed=max(0, freed),
            level_used=self.level,
            recovery_hints=[
                "recent_files",
                "active_plan",
                "active_skill",
                "pending_tasks",
            ],
        )


class CompressionPipeline:
    """Orchestrates the four-level compression: Mask → Snip → Collapse → Autocompact.

    - Mask is Level 1 (first, cheapest, reversible)
    - budget_ratio default is 0.65
    - CompactionLedger records every compression for auditing
    """

    def __init__(
        self,
        llm_client: ILLMClient,
        token_counter: Callable[[list[Message]], int],
        budget_ratio: float = 0.65,
    ) -> None:
        self.token_counter = token_counter
        self.budget_ratio = budget_ratio
        self._ledger = CompactionLedger()
        self.strategies: list[tuple[str, CompressionStrategy]] = [
            ("Mask", MaskStrategy(token_counter)),
            ("Snip", SnipStrategy(token_counter)),
            ("Collapse", CollapseStrategy(token_counter)),
            ("Autocompact", AutocompactStrategy(llm_client, token_counter)),
        ]

    @property
    def ledger(self) -> CompactionLedger:
        return self._ledger

    def should_compress(self, messages: list[Message], max_tokens: int) -> bool:
        """Check if compression is needed."""
        current = self.token_counter(messages)
        return current > max_tokens * self.budget_ratio

    async def compact(
        self,
        messages: list[Message],
        max_tokens: int,
        reason: str = "",
    ) -> CompressionResult:
        """Run compression pipeline until budget is met or all strategies exhausted."""
        current_tokens = self.token_counter(messages)
        budget = int(max_tokens * self.budget_ratio)

        if current_tokens <= budget:
            return CompressionResult(
                messages=list(messages),
                tokens_freed=0,
                level_used=0,
            )

        request = CompressionRequest(
            messages=list(messages),
            token_budget=budget,
            current_tokens=current_tokens,
            reason=reason,
        )

        # Try each strategy in order
        for strategy_name, strategy in self.strategies:
            result = await strategy.compress(request)
            if result is None:
                continue
            # Record in compaction ledger
            self._ledger.record(
                level=result.level_used,
                tokens_freed=result.tokens_freed,
                reason=reason,
                strategy_name=strategy_name,
            )
            # Check if budget is now met
            new_tokens = self.token_counter(result.messages)
            if new_tokens <= budget:
                return result
            # Otherwise continue with next strategy
            request = CompressionRequest(
                messages=result.messages,
                token_budget=budget,
                current_tokens=new_tokens,
                reason=reason,
            )

        # All strategies exhausted - emergency snip
        return self._emergency_snip(request)

    def _emergency_snip(self, request: CompressionRequest) -> CompressionResult:
        """Emergency: keep only system messages + last 4 messages."""
        messages = request.messages
        system_msgs = [m for m in messages if m.role == "system"]
        other_msgs = [m for m in messages if m.role != "system"]
        kept = system_msgs + other_msgs[-4:]

        freed = request.current_tokens - self.token_counter(kept)

        return CompressionResult(
            messages=kept,
            tokens_freed=max(0, freed),
            level_used=4,
            recovery_hints=["emergency_truncation"],
        )
