"""Tests for the four-level compression pipeline (Mask → Snip → Collapse → Autocompact)."""

import pytest

from dawu_agent.context.compression import (
    AutocompactStrategy,
    CompressionPipeline,
    CompressionRequest,
    MaskStrategy,
    SnipStrategy,
)
from dawu_agent.llm.base import ILLMClient, LLMResponse, Message, ModelCapability


class MockLLMClient(ILLMClient):
    """Mock LLM client: 1 token per 4 chars, canned summary."""

    def __init__(self):
        self.call_count = 0

    def count_tokens(self, messages):
        return sum(len(m.content or "") // 4 for m in messages)

    async def chat(self, messages, tools=None):
        self.call_count += 1
        return LLMResponse(content="SUMMARY: user wanted X; done Y.")

    async def chat_stream(self, messages, tools=None):
        yield type("Chunk", (), {"content": "", "tool_call": None, "finish_reason": "stop"})()

    async def validate_model(self):
        return ModelCapability(available=True)


def _count(messages):
    return sum(len(m.content or "") // 4 for m in messages)


class TestTokenEstimate:
    def test_cjk_chars_are_not_underestimated(self):
        from dawu_agent.llm.token_counter import UnifiedTokenCounter

        counter = UnifiedTokenCounter()
        # 一个不命中 tiktoken 的模型名 → 走启发式估算
        zh = counter.count("武汉大学图书馆建设情况统计", "unknown-model")
        ascii_text = counter.count("abcd", "unknown-model")
        # 12 个中文字符应接近 12 token，而不是 12/4=3
        assert zh >= 10
        assert ascii_text == 1


class TestMask:
    async def test_masks_long_tool_results_and_marks_them(self):
        strategy = MaskStrategy(_count, threshold=100)
        request = CompressionRequest(
            messages=[Message(role="tool", content="a" * 2000, tool_call_id="c")],
            token_budget=100,
            current_tokens=500,
        )
        result = await strategy.compress(request)
        assert result is not None
        assert result.level_used == 1
        assert "已遮蔽 (Mask)" in result.messages[0].content
        assert len(result.messages[0].content) < 2000

        # A second pass must not re-mask the same (already sentinel-carrying) message.
        again = await strategy.compress(
            CompressionRequest(result.messages, 100, _count(result.messages))
        )
        assert again is None

    async def test_short_results_untouched(self):
        strategy = MaskStrategy(_count, threshold=100)
        request = CompressionRequest(
            messages=[Message(role="tool", content="short", tool_call_id="c")],
            token_budget=100,
            current_tokens=1,
        )
        assert await strategy.compress(request) is None


class TestSnip:
    async def test_snip_keeps_system_prompt_and_recent_messages(self):
        strategy = SnipStrategy(_count)
        messages = [
            Message(role="system", content="SYS"),
            *[Message(role="user", content=f"m{i}" * 50) for i in range(12)],
        ]
        result = await strategy.compress(
            CompressionRequest(messages, token_budget=50, current_tokens=_count(messages))
        )
        assert result is not None
        assert result.level_used == 2
        assert result.messages[0].role == "system"
        assert result.messages[0].content == "SYS"
        injected = result.messages[1]
        assert injected.role == "user"  # never a mid-conversation system message
        assert "Snip" in injected.content
        assert len(result.messages) == 1 + 1 + 4  # system + digest + 4 kept

    async def test_too_little_history_returns_none(self):
        strategy = SnipStrategy(_count)
        messages = [Message(role="user", content="x" * 400) for _ in range(5)]
        assert await strategy.compress(
            CompressionRequest(messages, token_budget=1, current_tokens=_count(messages))
        ) is None


class TestAutocompact:
    async def test_summarizes_history_with_llm_and_is_async(self):
        llm = MockLLMClient()
        strategy = AutocompactStrategy(llm, _count)
        messages = [
            Message(role="system", content="SYS"),
            *[Message(role="user", content="x" * 400) for i in range(30)],
        ]
        result = await strategy.compress(
            CompressionRequest(messages, token_budget=100, current_tokens=_count(messages))
        )
        assert result is not None
        assert result.level_used == 4
        assert llm.call_count == 1  # plain chat fallback used, awaited not blocked
        # P2-3: system prompt is preserved; digest stays a user message.
        assert result.messages[0].role == "system"
        assert result.messages[0].content == "SYS"
        digest = result.messages[1]
        assert "SUMMARY" in digest.content
        assert digest.role == "user"


class TestPipeline:
    @pytest.fixture
    def pipeline(self):
        llm = MockLLMClient()
        return CompressionPipeline(llm, llm.count_tokens, budget_ratio=0.65)

    def test_should_compress_when_over_budget(self, pipeline):
        messages = [Message(role="user", content="x" * 4000)]
        assert pipeline.should_compress(messages, 1000)

    def test_should_not_compress_when_under_budget(self, pipeline):
        messages = [Message(role="user", content="x" * 100)]
        assert not pipeline.should_compress(messages, 10000)

    def test_pipeline_has_four_levels_in_order(self, pipeline):
        assert [name for name, _ in pipeline.strategies] == [
            "Mask", "Snip", "Collapse", "Autocompact",
        ]
        assert [s.level for _, s in pipeline.strategies] == [1, 2, 3, 4]

    async def test_under_budget_is_a_noop(self, pipeline):
        messages = [Message(role="user", content="x" * 100)]
        result = await pipeline.compact(messages, 10000)
        assert result.level_used == 0
        assert result.messages == messages

    async def test_mask_runs_before_snip(self, pipeline):
        # 20k chars ≈ 5k tokens: over the 4k-token mask threshold.
        messages = [
            Message(role="system", content="SYS"),
            Message(role="user", content="q"),
            Message(role="assistant", content="", tool_calls=[]),
            Message(role="tool", content="r" * 20000, tool_call_id="c"),
        ]
        result = await pipeline.compact(messages, 4000)
        assert result.level_used == 1
        assert pipeline.ledger.total_freed() >= result.tokens_freed

    async def test_emergency_snip_keeps_system_and_last_four(self, pipeline):
        messages = [Message(role="system", content="SYS")] + [
            Message(role="user", content="x" * 1000) for _ in range(50)
        ]
        result = await pipeline.compact(messages, 10)
        # Snip / Autocompact should already bring it down; whatever level is
        # used, the system prompt must survive.
        assert result.messages[0].role == "system"
        assert len(result.messages) <= 12
