"""Tests for the budget degradation chain and its wiring into the Agent."""

import pytest

from dawu_agent.core.budget import Budget, BudgetConfig, DegradationLevel


class TestBudget:
    def test_unlimited_by_default(self):
        budget = Budget(BudgetConfig())
        budget.record_tokens(10**9)
        budget.record_turn()
        assert budget.check() == DegradationLevel.NONE
        assert not budget.should_skip_non_critical()
        assert not budget.should_force_compress()

    def test_progressive_degradation_on_token_budget(self):
        budget = Budget(BudgetConfig(max_tokens=1000))
        budget.record_tokens(850)  # ≥ 80% trigger
        assert budget.check() == DegradationLevel.MODEL_DOWNGRADE
        assert budget.check() == DegradationLevel.SKIP_NON_CRITICAL
        assert budget.should_skip_non_critical()
        assert budget.check() == DegradationLevel.REDUCE_CONTEXT
        assert budget.should_force_compress()

    def test_abort_when_budget_exceeded(self):
        budget = Budget(BudgetConfig(max_tokens=1000))
        budget.record_tokens(1000)
        assert budget.check() == DegradationLevel.ABORT
        assert "token budget exceeded" in (budget.abort_reason() or "")

    def test_abort_on_turn_limit(self):
        budget = Budget(BudgetConfig(max_turns=2))
        budget.record_turn()
        budget.record_turn()
        assert budget.check() == DegradationLevel.ABORT
        assert "turn budget exceeded" in (budget.abort_reason() or "")

    def test_level_never_downgrades(self):
        budget = Budget(BudgetConfig(max_tokens=100))
        budget.record_tokens(90)
        assert budget.check() >= DegradationLevel.MODEL_DOWNGRADE
        # Spending less on the next call must not reset the degradation level.
        assert budget.check() >= DegradationLevel.MODEL_DOWNGRADE

    def test_cost_accrues_from_tokens_when_rate_configured(self):
        budget = Budget(BudgetConfig(max_cost_usd=1.0, cost_per_1k_tokens=0.5))
        budget.record_tokens(2000)
        assert budget.usage.cost_used == pytest.approx(1.0)
        assert budget.check() == DegradationLevel.ABORT

    def test_record_tokens_ignores_non_positive(self):
        budget = Budget(BudgetConfig())
        budget.record_tokens(0)
        budget.record_tokens(-5)
        assert budget.usage.tokens_used == 0


class TestAgentBudgetWiring:
    @pytest.fixture
    def agent(self):
        from dawu_agent.config.loader import Settings
        from dawu_agent.core.agent import Agent
        from dawu_agent.observability.telemetry import TelemetryManager

        return Agent(settings=Settings(), telemetry=TelemetryManager(Settings()))

    def test_default_budget_has_no_session_caps(self, agent):
        # 未配置 agent.budget 时不设会话级上限；轮次上限由 state.max_turns 按单次消息执行。
        budget = agent._build_budget()
        assert budget.usage.tokens_budget == 0
        assert budget.usage.turns_budget == 0

    def test_explicit_budget_from_settings(self, agent):
        agent.settings.agent.budget = {
            "max_tokens": 5000,
            "max_cost_usd": 2.0,
            "unknown_key": 1,  # ignored rather than crashing
        }
        budget = agent._build_budget()
        assert budget.usage.tokens_budget == 5000
        assert budget.usage.cost_budget == 2.0

    def test_degradation_aborts_session_when_turns_exhausted(self, agent):
        agent._budget = Budget(BudgetConfig(max_turns=1))
        agent._budget.record_turn()
        assert agent._apply_budget_degradation() is True
        assert "turn budget exceeded" in (agent._budget.abort_reason() or "")

    def test_degradation_continues_while_under_budget(self, agent):
        agent._budget = Budget(BudgetConfig(max_tokens=1000))
        assert agent._apply_budget_degradation() is False
        assert agent._budget_downgraded is False

    def test_llm_spend_is_charged_to_budget(self, agent):
        class Counter:
            @staticmethod
            def count_tokens(messages):
                return sum(len(m.content) for m in messages)

        from dawu_agent.llm.base import ToolCall

        agent._budget = Budget(BudgetConfig())
        agent._llm_client = Counter()
        agent._record_llm_spend(100, "hello", [ToolCall(id="1", name="t", arguments={})])
        assert agent._budget.usage.tokens_used == 100 + len("hello") + len("t {}")
