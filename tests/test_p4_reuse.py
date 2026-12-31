"""P4 经验复用测试：实体映射、参数化配方、R1/R4 保护与报告骨架。"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from dawu_agent.config.loader import DataSourceConfig
from dawu_agent.data.analyst import DataAnalyst
from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.connections import ConnectionManager
from dawu_agent.data.entities import EntityResolver
from dawu_agent.data.executor import ReadOnlyExecutor
from dawu_agent.data.intent import AnalysisIntent, SourceContext, parse_intent
from dawu_agent.data.knowledge import KnowledgeBase
from dawu_agent.data.planner import plan_query
from dawu_agent.data.recipes import (
    QueryRecipe,
    RecipeStep,
    RecipeStore,
    RecipeValidationError,
    Slot,
    render_sql,
    scan_unparameterised,
)
from dawu_agent.data.semantic_store import MetricDefinition, SemanticStore
from dawu_agent.data.survey import DataSurveyor
from dawu_agent.tools.builtin.data_tools import ReportGenerateTool
from dawu_agent.tools.builtin.db_tools import RunQueryRecipeTool, SaveQueryRecipeTool

SOURCE = "eval_library"


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    """A tiny library archive: a school dictionary plus one fact table."""
    work = tmp_path_factory.mktemp("p4")
    db_path = work / "library.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        "CREATE TABLE school_dict (school_name TEXT, upload_domain TEXT, school_code TEXT);"
        "INSERT INTO school_dict VALUES"
        " ('武汉大学', '4142010486', '4142010486'),"
        " ('华中科技大学', '4142010487', '4142010487');"
        "CREATE TABLE library_stats (upload_domain TEXT, books REAL, seats INTEGER);"
        "INSERT INTO library_stats VALUES ('4142010486', 689.0, 6310),"
        " ('4142010487', 0.0, 0);"
    )
    conn.commit()
    conn.close()

    manager = ConnectionManager()
    manager.add_source(DataSourceConfig(name=SOURCE, url=f"sqlite:///{db_path}"))
    catalog = DataCatalog(work / "catalog.db")
    DataSurveyor(manager, catalog, base_dir=work / "archive").survey(SOURCE)
    semantic = SemanticStore(work / "semantic")
    semantic.save_metric(
        MetricDefinition(
            name="books",
            display_name="馆藏图书",
            aliases=["馆藏图书", "藏书"],
            expression="SUM(library_stats.books)",
            source=SOURCE,
            grain="school",
        )
    )
    semantic.sync_to_catalog(catalog)
    executor = ReadOnlyExecutor(manager, catalog=catalog, results_dir=work / "results")

    entities_dir = work / "semantic" / "entities"
    entities_dir.mkdir(parents=True, exist_ok=True)
    (entities_dir / "school.yaml").write_text(
        "name: school\n"
        "source: ''\n"
        "display_name: 高校\n"
        "keywords: [大学]\n"
        "lookup:\n"
        f"  source: {SOURCE}\n"
        "  table: school_dict\n"
        "  name_columns: [school_name]\n"
        "  value_columns: {upload_domain: upload_domain, school_code: school_code}\n",
        encoding="utf-8",
    )
    return {
        "work": work,
        "catalog": catalog,
        "semantic": semantic,
        "executor": executor,
        "manager": manager,
        "ctx": SourceContext.load(catalog, SOURCE),
        "resolver": EntityResolver(executor, entities_dir),
        "recipes_dir": work / "recipes",
    }


def _recipe(
    *,
    name: str = "library_overview",
    sql: str = "SELECT books, seats FROM library_stats WHERE upload_domain = {{upload_domain}}",
    status: str = "verified",
    assertions: list[dict] | None = None,
    keywords: list[str] | None = None,
    updated_at: str = "",
) -> QueryRecipe:
    return QueryRecipe(
        name=name,
        source=SOURCE,
        display_name="图书馆总览",
        keywords=keywords or ["图书馆"],
        status=status,
        signature={"tables": ["library_stats"], "metrics": ["books"]},
        slots=[Slot(name="upload_domain", type="str", from_="entity.upload_domain")],
        steps=[
            RecipeStep(
                name="overview",
                title="图书馆指标",
                sql=sql,
                assertions=assertions if assertions is not None else [{"kind": "non_empty"}],
            )
        ],
        notes=["图书单位万册"],
        updated_at=updated_at,
    )


class TestEntityMapping:
    def test_resolves_name_to_codes_and_lists_known_values(self, library):
        resolved = asyncio.run(library["resolver"].resolve("武汉大学图书馆馆藏"))
        assert resolved is not None and resolved.name == "武汉大学"
        assert resolved.values["upload_domain"] == "4142010486"
        assert resolved.values["entity_name"] == "武汉大学"

        universe = asyncio.run(library["resolver"].known_values("school"))
        assert {"4142010486", "4142010487"} <= universe

    def test_question_without_keyword_is_not_resolved(self, library):
        assert asyncio.run(library["resolver"].resolve("订单金额合计")) is None


class TestRecipeStore:
    def test_roundtrip_and_render_sql(self, library):
        store = RecipeStore(library["recipes_dir"])
        path = store.save(_recipe())
        assert path.exists()
        loaded = store.get("library_overview", SOURCE)
        assert loaded is not None and loaded.status == "verified"
        sql = render_sql(loaded.steps[0].sql, loaded.slots, {"upload_domain": "4142010486"})
        assert "upload_domain = '4142010486'" in sql

    def test_unparameterised_constant_is_rejected(self, library):
        store = RecipeStore(library["recipes_dir"])
        bad = _recipe(
            name="bad_recipe",
            sql="SELECT books FROM library_stats WHERE upload_domain = '4142010486'",
        )
        with pytest.raises(RecipeValidationError):
            store.save(bad)
        assert scan_unparameterised("SELECT 1 WHERE x = '4142010486'") == ["4142010486"]

    def test_only_verified_recipes_are_matched_by_default(self, library):
        store = RecipeStore(library["recipes_dir"])
        store.save(_recipe(name="candidate_recipe", status="candidate", keywords=["藏书"]))
        assert [r.name for r in store.match("图书馆藏书", SOURCE)] == ["library_overview"]
        both = store.match("图书馆藏书", SOURCE, include_candidates=True)
        assert {r.name for r in both} >= {"library_overview", "candidate_recipe"}

    def test_stale_recipe_fails_freshness(self, library):
        store = RecipeStore(library["recipes_dir"])
        old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat(timespec="seconds")
        recipe = _recipe(name="stale_recipe", keywords=["馆舍"])
        recipe.freshness = {"max_age_days": 1}
        recipe.updated_at = old
        assert store.is_fresh(recipe)[0] is False


class TestPlannerReuse:
    def test_recipe_hit_renders_sql_and_marks_origin(self, library):
        store = RecipeStore(library["recipes_dir"])
        store.save(_recipe())
        intent = parse_intent(
            "武汉大学图书馆馆藏图书", SOURCE, library["semantic"], library["ctx"]
        )
        intent.entities = {"upload_domain": "4142010486", "entity_name": "武汉大学"}
        plan = plan_query(intent, library["ctx"], library["catalog"], recipes=store)
        assert plan.origin == "recipe" and plan.recipe_name == "library_overview"
        assert "4142010486" in (plan.sql or "")

    def test_verified_reuse_is_skipped_when_it_pins_another_entity(self, library):
        library["catalog"].add_verified_query(
            question="武汉大学图书馆馆藏图书",
            sql="SELECT SUM(books) FROM library_stats WHERE upload_domain = '4142010487'",
            source_name=SOURCE,
            dialect="sqlite",
        )
        intent = parse_intent(
            "武汉大学图书馆馆藏图书", SOURCE, library["semantic"], library["ctx"]
        )
        intent.entities = {
            "upload_domain": "4142010486",
            "_universe": ["4142010486", "4142010487"],
        }
        plan = plan_query(intent, library["ctx"], library["catalog"])
        assert plan.origin != "verified"
        assert any("跳过整句复用" in note for note in plan.notes)


class TestAnalystRecipe:
    def test_answer_uses_recipe_and_records_entities(self, library):
        store = RecipeStore(library["recipes_dir"])
        store.save(_recipe())
        analyst = DataAnalyst(
            library["catalog"],
            library["executor"],
            library["semantic"],
            KnowledgeBase(library["work"] / "knowledge"),
            entity_resolver=library["resolver"],
            recipe_store=store,
        )
        result = asyncio.run(analyst.answer("武汉大学图书馆馆藏图书", source=SOURCE))
        assert result.status == "answered", result.notes
        assert result.plan["origin"] == "recipe"
        assert result.rows and result.rows[0]["books"] == 689.0
        assert any("实体解析" in note for note in result.notes)

    def test_failed_recipe_assertion_falls_back_to_rules(self, library):
        store = RecipeStore(library["recipes_dir"])
        store.save(
            _recipe(
                name="broken_assertion",
                assertions=[
                    {
                        "kind": "grain_no_fanout",
                        "base_count_sql": "SELECT COUNT(*) FROM library_stats",
                        "joined_count_sql": "SELECT 1",
                    }
                ],
            )
        )
        analyst = DataAnalyst(
            library["catalog"],
            library["executor"],
            library["semantic"],
            KnowledgeBase(library["work"] / "knowledge"),
            entity_resolver=library["resolver"],
            recipe_store=store,
        )
        result = asyncio.run(analyst.answer("武汉大学图书馆馆藏图书", source=SOURCE))
        assert any("回退" in note for note in result.notes)
        assert result.plan["origin"] in {"rules", "llm"}


class TestRecipeTools:
    def test_save_then_run_through_the_tool(self, library, tmp_path):
        subsystem = _subsystem(library)

        saved = asyncio.run(
            SaveQueryRecipeTool(subsystem).execute(
                {
                    "name": "tool_recipe",
                    "source": SOURCE,
                    "keywords": ["图书馆"],
                    "slots": [
                        {"name": "upload_domain", "type": "str", "from": "entity.upload_domain"}
                    ],
                    "steps": [
                        {
                            "name": "overview",
                            "sql": "SELECT books FROM library_stats"
                            " WHERE upload_domain = {{upload_domain}}",
                        }
                    ],
                    "example_values": {"upload_domain": "4142010486"},
                    "confirm": True,
                }
            )
        )
        assert saved.success, saved.error
        assert saved.data["status"] == "verified"

        run = asyncio.run(
            RunQueryRecipeTool(subsystem).execute(
                {"source": SOURCE, "name": "tool_recipe", "question": "武汉大学图书馆"}
            )
        )
        assert run.success, run.error
        assert run.data["steps"][0]["row_count"] == 1
        assert run.data["slots"]["upload_domain"] == "4142010486"

    def test_save_rejects_hardcoded_codes(self, library):
        subsystem = _subsystem(library)
        denied = asyncio.run(
            SaveQueryRecipeTool(subsystem).execute(
                {
                    "name": "hardcoded",
                    "source": SOURCE,
                    "steps": [
                        {
                            "sql": "SELECT books FROM library_stats"
                            " WHERE upload_domain = '4142010486'"
                        }
                    ],
                }
            )
        )
        assert not denied.success and "unparameterised" in denied.error


def _subsystem(library):
    from types import SimpleNamespace

    store = RecipeStore(library["recipes_dir"])
    return SimpleNamespace(
        catalog=library["catalog"],
        executor=library["executor"],
        semantic=library["semantic"],
        knowledge=KnowledgeBase(library["work"] / "knowledge"),
        manager=library["manager"],
        entity_resolver=library["resolver"],
        recipe_store=store,
        llm=None,
    )


class TestReportTemplate:
    def test_template_placeholders_are_substituted(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        template_dir = tmp_path / "data_catalog" / "report_templates"
        template_dir.mkdir(parents=True)
        (template_dir / "school.yaml").write_text(
            "title: '{{school}}评估报告'\n"
            "subtitle: '数据快照 {{snapshot}}'\n"
            "sections:\n"
            "  - heading: 核心指标\n"
            "    type: kpi\n"
            "    items:\n"
            "      - {label: 纸质图书, value: '{{books}}', unit: 万册}\n",
            encoding="utf-8",
        )
        out = tmp_path / "out" / "report.html"
        result = asyncio.run(
            ReportGenerateTool().execute(
                {
                    "template": "school",
                    "params": {"school": "某某大学", "snapshot": "2026-12", "books": "689"},
                    "format": "html",
                    "output_path": str(out),
                }
            )
        )
        assert result.success, result.error
        content = out.read_text(encoding="utf-8")
        assert "某某大学评估报告" in content and "689" in content
        assert "{{school}}" not in content

    def test_missing_template_reports_available_names(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data_catalog" / "report_templates").mkdir(parents=True)
        result = asyncio.run(
            ReportGenerateTool().execute(
                {
                    "template": "nope",
                    "format": "html",
                    "output_path": str(tmp_path / "x.html"),
                }
            )
        )
        assert not result.success and "not found" in result.error


def test_intent_entities_default_is_independent():
    first = AnalysisIntent(question="a")
    second = AnalysisIntent(question="b")
    first.entities["upload_domain"] = "x"
    assert second.entities == {}
