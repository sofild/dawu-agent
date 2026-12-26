"""Tests for the evaluation runner's gating logic (no LLM calls)."""

import json

from evals import run as run_mod
from evals.scenarios import ALL_SCENARIOS, scenarios_for_suite


class TestSuiteSplit:
    def test_every_scenario_has_a_known_suite(self):
        assert {s.suite for s in ALL_SCENARIOS} <= {"capability", "regression"}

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
