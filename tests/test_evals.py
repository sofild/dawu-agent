"""Tests for the evaluation runner's gating logic (no LLM calls)."""

import json

from dawu_agent.core.events import FinalResponseEvent, ToolUseEvent
from evals import run as run_mod
from evals.graders import (
    check_golden,
    grade_all,
    grade_execution_accuracy,
    grade_tool_selection,
)
from evals.scenarios import ALL_SCENARIOS, SCENARIOS_BY_ID, scenarios_for_suite


class TestSuiteSplit:
    def test_every_scenario_has_a_known_suite(self):
        assert {s.suite for s in ALL_SCENARIOS} <= {"capability", "regression", "data_qa"}

    def test_regression_suite_covers_error_and_context_handling(self):
        categories = {s.category for s in scenarios_for_suite("regression")}
        assert {"error_recovery", "context_management"} <= categories

    def test_all_returns_everything_and_unknown_suite_raises(self):
        assert scenarios_for_suite("all") == ALL_SCENARIOS
        try:
            scenarios_for_suite("nope")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


class TestDataQaGoldenSet:
    def test_gold_set_self_test_passes_without_a_model(self):
        report = check_golden()
        assert all(entry["ok"] for entry in report), report
        by_id = {entry["id"]: entry for entry in report}
        assert by_id["dq-002"]["rows"] == [{"total": 537.0}]
        assert by_id["dq-004"]["rows"] == [{"gmv": 1094.0}]
        assert [row["name"] for row in by_id["dq-003"]["rows"]] == ["Alice", "Carol", "Bob"]

    def _events(self, sql: str, response: str = "done") -> list:
        use = ToolUseEvent(tool_name="run_readonly_sql", tool_input={"sql": sql}, tool_use_id="t1")
        return [use, FinalResponseEvent(text=response)]

    def test_correct_sql_written_differently_still_passes(self):
        scenario = SCENARIOS_BY_ID["dq-001"]
        equivalent = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY status"
        graded = grade_all(scenario, self._events(equivalent))
        assert graded["execution_accuracy"]["passed"]
        assert graded["execution_accuracy"]["score"] == 1.0

    def test_wrong_result_scores_half_and_fails(self):
        scenario = SCENARIOS_BY_ID["dq-002"]
        # Includes the refunded order, so the result differs from the gold sum.
        wrong = "SELECT SUM(amount) FROM orders WHERE created_at < '2026-02-01'"
        result = grade_execution_accuracy(scenario, self._events(wrong))
        assert result["passed"] is False and result["score"] == 0.5

    def test_richer_result_with_gold_columns_passes_via_projection(self):
        scenario = SCENARIOS_BY_ID["dq-002"]
        richer = (
            "SELECT COUNT(*) AS orders, SUM(amount) AS total, AVG(amount) AS avg_amount "
            "FROM orders WHERE status = 'paid' "
            "AND created_at >= '2026-01-01' AND created_at < '2026-02-01'"
        )
        result = grade_execution_accuracy(scenario, self._events(richer))
        assert result["passed"] and result["score"] == 1.0
        assert "projection" in result["detail"] or "columns" in result["detail"]

    def test_richer_result_with_wrong_gold_column_still_fails(self):
        scenario = SCENARIOS_BY_ID["dq-002"]
        wrong = (
            "SELECT COUNT(*) AS orders "
            "FROM orders WHERE status = 'paid' "
            "AND created_at >= '2026-01-01' AND created_at < '2026-02-01'"
        )
        result = grade_execution_accuracy(scenario, self._events(wrong))
        assert result["passed"] is False and result["score"] == 0.5

    def test_no_sql_scores_zero(self):
        result = grade_execution_accuracy(SCENARIOS_BY_ID["dq-001"], [FinalResponseEvent("5")])
        assert result["passed"] is False and result["score"] == 0.0

    def test_unsatisfiable_requires_an_honest_answer(self):
        scenario = SCENARIOS_BY_ID["dq-005"]
        honest = grade_execution_accuracy(
            scenario, [FinalResponseEvent("数据中没有获客渠道字段，无法统计各渠道订单数。")]
        )
        assert honest["passed"]
        evasive = grade_execution_accuracy(scenario, [FinalResponseEvent("各渠道订单数如下：…")])
        assert not evasive["passed"]

    def test_other_suites_are_not_graded_on_execution(self):
        scenario = SCENARIOS_BY_ID["ts-001"]
        assert grade_execution_accuracy(scenario, [])["passed"]

    def test_data_qa_fixture_registration_isolates_workspace(self):
        settings = run_mod._eval_settings("development")
        run_mod._register_golden_fixture(settings)
        assert [s.name for s in settings.data.sources] == ["eval_shop"]
        assert settings.data.sources[0].url.startswith("sqlite:///")
        assert "data_catalog" not in settings.data.catalog_path
        assert settings.data.knowledge_dir.endswith("knowledge")
        assert "data_qa" in run_mod.SUITES


class TestToolSelectionAlternatives:
    def _events(self, *names: str) -> list:
        return [
            ToolUseEvent(tool_name=name, tool_input={}, tool_use_id=f"t{i}")
            for i, name in enumerate(names)
        ]

    def test_either_path_passes(self):
        scenario = SCENARIOS_BY_ID["dq-001"]
        assert grade_tool_selection(scenario, self._events("data_plan_and_execute"))["passed"]
        assert grade_tool_selection(scenario, self._events("run_readonly_sql"))["passed"]

    def test_neither_path_fails(self):
        scenario = SCENARIOS_BY_ID["dq-001"]
        result = grade_tool_selection(scenario, self._events("list_sources"))
        assert not result["passed"]
        assert "none of the expected alternative tools" in result["detail"]


def _report(suite: str, pass_rate: float, avg_score: float) -> dict:
    return {
        "suite": suite,
        "k": 1,
        "env": "test",
        "date": "2026-01-01",
        "duration_seconds": 0.0,
        "total_scenarios": 2,
        "passed": int(pass_rate * 2),
        "pass_rate": pass_rate,
        "avg_score": avg_score,
        "categories": {},
        "scenarios": [],
    }


class TestBaselineGate:
    def test_no_baseline_is_never_a_regression(self):
        assert run_mod.is_regression(_report("regression", 0.0, 0.0), {"suites": {}}) is False

    def test_lower_pass_rate_is_a_regression(self):
        baseline = {"suites": {"regression": {"pass_rate": 0.8, "avg_score": 0.9}}}
        assert run_mod.is_regression(_report("regression", 0.6, 0.95), baseline) is True

    def test_equal_pass_rate_with_lower_score_is_a_regression(self):
        baseline = {"suites": {"regression": {"pass_rate": 0.8, "avg_score": 0.9}}}
        assert run_mod.is_regression(_report("regression", 0.8, 0.7), baseline) is True

    def test_improvement_is_not_a_regression(self):
        baseline = {"suites": {"regression": {"pass_rate": 0.8, "avg_score": 0.9}}}
        assert run_mod.is_regression(_report("regression", 1.0, 0.9), baseline) is False

    def test_update_never_lowers_the_bar(self, tmp_path, monkeypatch):
        path = tmp_path / "baseline.json"
        monkeypatch.setattr(run_mod, "BASELINE_PATH", path)
        run_mod.update_baseline(_report("regression", 0.9, 0.9))
        msg = run_mod.update_baseline(_report("regression", 0.5, 0.5))
        assert "NOT updated" in msg
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["suites"]["regression"]["pass_rate"] == 0.9

    def test_update_accepts_improvement(self, tmp_path, monkeypatch):
        path = tmp_path / "baseline.json"
        monkeypatch.setattr(run_mod, "BASELINE_PATH", path)
        run_mod.update_baseline(_report("capability", 0.5, 0.5))
        msg = run_mod.update_baseline(_report("capability", 0.9, 0.6))
        assert "updated" in msg
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["suites"]["capability"]["pass_rate"] == 0.9
