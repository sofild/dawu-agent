"""Shared fixtures: the golden shop source, surveyed and with all relationships confirmed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dawu_agent.config.loader import DataSourceConfig
from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.connections import ConnectionManager
from dawu_agent.data.executor import ReadOnlyExecutor
from dawu_agent.data.intent import SourceContext
from dawu_agent.data.semantic_store import MetricDefinition, SemanticStore
from dawu_agent.data.survey import DataSurveyor
from evals.golden import KNOWLEDGE_DIR, build_fixture

SOURCE = "eval_shop"


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    """The golden shop fixture, surveyed with its knowledge dictionary, all FKs confirmed."""
    work = tmp_path_factory.mktemp("shop")
    manager = ConnectionManager()
    manager.add_source(DataSourceConfig(name=SOURCE, url=f"sqlite:///{build_fixture()}"))
    catalog = DataCatalog(work / "catalog.db")
    semantic = SemanticStore(work / "semantic")
    semantic.save_metric(
        MetricDefinition(
            name="gmv",
            display_name="GMV",
            aliases=["成交总额"],
            expression="SUM(orders.amount)",
            filters=["orders.status = 'paid'"],
            grain="order",
            source=SOURCE,
        )
    )
    DataSurveyor(manager, catalog, base_dir=work / "archive", knowledge_dir=KNOWLEDGE_DIR).survey(
        SOURCE
    )
    for rel in catalog.list_relationships(source_name=SOURCE):
        if rel["status"] != "confirmed":
            assert catalog.set_relationship_status(rel["id"], "confirmed", "test")
    return SimpleNamespace(
        manager=manager,
        catalog=catalog,
        semantic=semantic,
        ctx=SourceContext.load(catalog, SOURCE),
        executor=ReadOnlyExecutor(manager, catalog=catalog, results_dir=work / "results"),
    )
