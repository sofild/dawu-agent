"""Evaluation runner with pass^k and baseline gating.

Usage (from the project root, ``PYTHONPATH=src``)::

    python evals/run.py --suite regression --k 2
    python evals/run.py --suite all --k 3 --update-baseline
    python evals/run.py --suite regression --fail-on-regression   # CI gate
    python evals/run.py --suite data_qa --k 1                     # needs a model key
    python evals/run.py --check-golden                             # fixture self-test, no key

pass^k: a scenario counts as passed only when **all** ``k`` runs pass.  A
single flaky failure is therefore visible instead of being averaged away.

Baseline (``evals/baseline.json``) stores ``pass_rate`` / ``avg_score`` per
suite.  ``--update-baseline`` writes a new baseline only when the result is
not worse than the stored one, so a bad run can never lower the bar.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
# Allow `python evals/run.py` from a source checkout without installing.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dawu_agent.config.loader import ConfigLoader, DataSourceConfig, Settings  # noqa: E402
from dawu_agent.core.agent import Agent  # noqa: E402
from dawu_agent.core.events import AgentEvent, ErrorEvent, ToolUseEvent  # noqa: E402
from dawu_agent.data.survey import DataSurveyor  # noqa: E402
from dawu_agent.observability.telemetry import TelemetryManager  # noqa: E402
from evals.graders import grade_all  # noqa: E402
from evals.scenarios import EvalScenario, scenarios_for_suite  # noqa: E402

BASELINE_PATH = ROOT / "evals" / "baseline.json"
SUITES = ("capability", "regression", "data_qa")


def _eval_settings(env: str) -> Settings:
    """Settings for evaluation runs: deterministic, no vector memory / DSPy."""
    settings = ConfigLoader().load(env=env)
    settings.enable_vector_memory = False
    settings.enable_multi_agent = False
    settings.use_dspy = False
    return settings


def _register_golden_fixture(settings: Settings) -> None:
    """Point the agent's data subsystem at the golden fixture only.

    Catalog, semantic dir and result spills go to the fixture's temp directory
    so an eval run never touches ``data_catalog/`` or ``workspace/`` in the
    checkout; the knowledge base is the real ``evals/golden/knowledge``.
    """
    from evals.golden import FIXTURE_SOURCE, KNOWLEDGE_DIR, build_fixture

    db_path = build_fixture(fresh=True)
    work = db_path.parent
    settings.data.sources = [
        DataSourceConfig(
            name=FIXTURE_SOURCE,
            url=f"sqlite:///{db_path}",
            description="Golden shop fixture for the data_qa eval suite",
        )
    ]
    settings.data.catalog_path = str(work / "catalog.db")
    settings.data.semantic_dir = str(work / "semantic")
    settings.data.knowledge_dir = str(KNOWLEDGE_DIR)
    settings.data.results_dir = str(work / "results")
    _seed_fixture_metrics(settings, FIXTURE_SOURCE)


def _seed_fixture_metrics(settings: Settings, source: str) -> None:
    """Write the semantic-layer metric definitions the golden shop is graded on.

    A real deployment builds these during survey / via ``save_verified_query``;
    the throw-away fixture dir starts empty, so ``lookup_metric`` would never
    resolve anything without this.
    """
    from dawu_agent.data.semantic_store import MetricDefinition, SemanticStore

    store = SemanticStore(settings.data.semantic_dir)
    store.save_metric(
        MetricDefinition(
            name="gmv",
            display_name="GMV",
            aliases=["成交总额", "销售额"],
            expression="SUM(orders.amount)",
            filters=["orders.status = 'paid'"],
            dimensions=["orders.created_at", "orders.status"],
            source=source,
        )
    )


def _survey_fixture(settings: Settings, agent: Agent) -> None:
    """Archive the golden source (schema + confirmed FKs) like a real deployment would.

    Without this the catalog is empty, ``data_plan_and_execute`` reports
    ``blocked`` ("source not surveyed") and the analyst chain never runs.
    """
    subsystem = agent._data_subsystem  # noqa: SLF001 - eval harness wiring
    if subsystem is None:
        return
    from evals.golden import FIXTURE_SOURCE

    DataSurveyor(
        subsystem.manager,
        subsystem.catalog,
        base_dir=Path(settings.data.catalog_path).parent,
        knowledge_dir=Path(settings.data.knowledge_dir),
    ).survey(FIXTURE_SOURCE)
    # The fixture's FKs are real; confirm every inferred relation so the
    # planner may JOIN (it only trusts confirmed relationships).
    for rel in subsystem.catalog.list_relationships(source_name=FIXTURE_SOURCE):
        if rel["status"] != "confirmed":
            subsystem.catalog.set_relationship_status(rel["id"], "confirmed", "eval")


async def run_scenario_once(settings: Settings, scenario: EvalScenario) -> list[AgentEvent]:
    """Run one scenario on a fresh agent and collect its event stream."""
    telemetry = TelemetryManager(settings)
    telemetry.initialize()
    agent = Agent(settings=settings, telemetry=telemetry)
    # Eval host: nobody is there to answer ASK prompts, so approve them. The
    # tools' own guarantees (read-only SQL, sandboxing) still bound the run.
    agent.set_permission_responder(lambda request: True)
    await agent.initialize()
    if scenario.suite == "data_qa":
        _survey_fixture(settings, agent)
    events: list[AgentEvent] = []
    try:
        async for event in agent.run_stream(scenario.user_input):
            events.append(event)
            if len(events) > 5000:  # hard stop against runaway loops
                break
    finally:
        await agent.shutdown()
    return events


def grade_run(scenario: EvalScenario, events: list[AgentEvent]) -> dict[str, Any]:
    """Grade one run: per-grader results plus aggregate pass / score."""
    graded = grade_all(scenario, events)
    scores = [g["score"] for g in graded.values()]
    errors = [e.error_type for e in events if isinstance(e, ErrorEvent)]
    tools_called = sorted({e.tool_name for e in events if isinstance(e, ToolUseEvent)})
    return {
        "passed": all(g["passed"] for g in graded.values()),
        "score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "graders": graded,
        "tools_called": tools_called,
        "errors": errors,
        "turns": sum(1 for e in events if e.type == "turn_start"),
    }


async def evaluate(
    suite: str, k: int, env: str, on_progress: Any | None = None
) -> dict[str, Any]:
    """Run every scenario of ``suite`` ``k`` times; return the report dict."""
    scenarios = scenarios_for_suite(suite)
    settings = _eval_settings(env)
    if suite in ("data_qa", "all"):
        _register_golden_fixture(settings)
    results: list[dict[str, Any]] = []
    started = time.monotonic()

    for scenario in scenarios:
        runs: list[dict[str, Any]] = []
        for attempt in range(1, k + 1):
            events = await run_scenario_once(settings, scenario)
            run = grade_run(scenario, events)
            run["attempt"] = attempt
            runs.append(run)
            if on_progress:
                on_progress(scenario, run)
        results.append({
            "id": scenario.id,
            "name": scenario.name,
            "category": scenario.category,
            "suite": scenario.suite,
            # pass^k: every attempt must pass
            "passed": all(r["passed"] for r in runs),
            "score": round(sum(r["score"] for r in runs) / len(runs), 4),
            "runs": runs,
        })

    passed = sum(1 for r in results if r["passed"])
    categories: dict[str, dict[str, float]] = {}
    for r in results:
        bucket = categories.setdefault(r["category"], {"passed": 0, "count": 0, "score": 0.0})
        bucket["count"] += 1
        bucket["passed"] += int(r["passed"])
        bucket["score"] += r["score"]
    for bucket in categories.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["count"], 4)
        bucket["avg_score"] = round(bucket.pop("score") / bucket["count"], 4)

    return {
        "suite": suite,
        "k": k,
        "env": env,
        "date": date.today().isoformat(),
        "duration_seconds": round(time.monotonic() - started, 1),
        "total_scenarios": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "avg_score": round(sum(r["score"] for r in results) / len(results), 4) if results else 0.0,
        "categories": categories,
        "scenarios": results,
    }


# ── Baseline handling ────────────────────────────────────────────────────


def load_baseline() -> dict[str, Any]:
    if BASELINE_PATH.exists():
        return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    return {"suites": {}, "last_updated": None}


def _baseline_entry(baseline: dict[str, Any], suite: str) -> dict[str, Any] | None:
    suites = baseline.get("suites", {})
    entry = suites.get(suite)
    # Legacy flat baselines (whole-file pass_rate) only cover "all".
    if entry is None and suite == "all" and "pass_rate" in baseline:
        return {"pass_rate": baseline["pass_rate"], "avg_score": baseline.get("avg_score", 0.0)}
    return entry


def is_regression(report: dict[str, Any], baseline: dict[str, Any]) -> bool:
    """A report regresses when pass_rate drops, or stays equal with a lower avg_score."""
    entry = _baseline_entry(baseline, report["suite"])
    if entry is None:
        return False  # nothing to compare against — never a regression
    if report["pass_rate"] < entry["pass_rate"]:
        return True
    return report["pass_rate"] == entry["pass_rate"] and report["avg_score"] < entry["avg_score"]


def update_baseline(report: dict[str, Any]) -> str:
    """Write the report into the baseline unless it would lower the bar."""
    baseline = load_baseline()
    entry = _baseline_entry(baseline, report["suite"])
    if entry is not None and is_regression(report, baseline):
        return (
            f"baseline NOT updated: {report['suite']} pass_rate {report['pass_rate']} / "
            f"avg_score {report['avg_score']} is worse than baseline "
            f"{entry['pass_rate']} / {entry['avg_score']}"
        )
    baseline.setdefault("suites", {})[report["suite"]] = {
        "pass_rate": report["pass_rate"],
        "avg_score": report["avg_score"],
        "k": report["k"],
        "total_scenarios": report["total_scenarios"],
        "categories": report["categories"],
    }
    baseline["last_updated"] = report["date"]
    BASELINE_PATH.write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return f"baseline updated for suite '{report['suite']}'"


# ── Golden-set self-test ────────────────────────────────────────────────


def _print_golden_check() -> int:
    """Run every gold SQL on the fixture and print the expected results."""
    from evals.graders import check_golden

    print("=== data_qa golden set check ===")
    failed = 0
    for entry in check_golden():
        mark = "OK  " if entry["ok"] else "FAIL"
        print(f"  [{mark}] {entry['id']:<8} {entry['name']:<34} rows={entry['rows']}")
        failed += int(not entry["ok"])
    print("RESULT: OK" if not failed else f"RESULT: {failed} gold SQL statement(s) failed")
    return 1 if failed else 0


# ── CLI ─────────────────────────────────────────────────────────────────


def _print_report(report: dict[str, Any], baseline: dict[str, Any]) -> None:
    regressed = is_regression(report, baseline)
    print(f"\n=== eval suite={report['suite']} k={report['k']} env={report['env']} ===")
    for s in report["scenarios"]:
        mark = "PASS" if s["passed"] else "FAIL"
        attempts = " ".join("✓" if r["passed"] else "✗" for r in s["runs"])
        print(f"  [{mark}] {s['id']:<10} {s['name']:<36} {attempts}  score={s['score']}")
        if not s["passed"]:
            last = s["runs"][-1]
            failing = [f"{n}: {g['detail']}" for n, g in last["graders"].items() if not g["passed"]]
            for line in failing[:3]:
                print(f"         - {line}")
    print(
        f"pass_rate={report['pass_rate']} ({report['passed']}/{report['total_scenarios']}) "
        f"avg_score={report['avg_score']} in {report['duration_seconds']}s"
    )
    if regressed:
        print("RESULT: REGRESSION against evals/baseline.json")
    else:
        print("RESULT: OK")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pass^k evaluation runner")
    parser.add_argument("--suite", default="all", choices=[*SUITES, "all"])
    parser.add_argument("--k", type=int, default=1, help="runs per scenario (pass^k)")
    parser.add_argument("--env", default=os.getenv("DAWU_ENV", "development"))
    parser.add_argument("--json", type=Path, default=None, help="write the full report here")
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument(
        "--fail-on-regression", action="store_true", help="exit 1 when below baseline"
    )
    parser.add_argument(
        "--check-golden",
        action="store_true",
        help="only self-test the data_qa golden set (no model key needed)",
    )
    args = parser.parse_args(argv)

    if args.check_golden:
        return _print_golden_check()

    settings = _eval_settings(args.env)
    if not settings.llm.get_profile().api_key:
        print(
            "No model API key configured (MODEL_API_KEY / ANTHROPIC_API_KEY). "
            "Evaluation needs a real LLM; nothing to run.",
            file=sys.stderr,
        )
        return 2

    def on_progress(scenario: EvalScenario, run: dict[str, Any]) -> None:
        print(f"  {scenario.id} run {run['attempt']}: {'pass' if run['passed'] else 'FAIL'} "
              f"(score={run['score']}, turns={run['turns']})")

    report = asyncio.run(evaluate(args.suite, max(1, args.k), args.env, on_progress))
    baseline = load_baseline()
    _print_report(report, baseline)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.update_baseline:
        print(update_baseline(report))

    if args.fail_on_regression and is_regression(report, baseline):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
