"""End-to-end tests for the offline survey pipeline (链路 A) and the semantic store."""

from __future__ import annotations

import json
import sqlite3

import pytest

from dawu_agent.config.loader import DataSourceConfig
from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.connections import ConnectionManager
from dawu_agent.data.dialects.base import ColumnMeta
from dawu_agent.data.semantic_store import MetricDefinition, MetricValidationError, SemanticStore
from dawu_agent.data.survey import DataSurveyor


def _build_db(path, with_tags: bool = True) -> None:
    conn = sqlite3.connect(path)
    script = """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, phone TEXT);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER REFERENCES customers(id),
            amount REAL,
            created_at TEXT
        );
        INSERT INTO customers VALUES (1, 'Alice', '13800000001'), (2, 'Bob', '13800000002');
        INSERT INTO orders VALUES (1, 1, 10.0, '2026-01-01'), (2, 2, 20.0, '2026-01-02');
    """
    if with_tags:
        script += "CREATE TABLE tags (id INTEGER PRIMARY KEY, label TEXT);"
    conn.executescript(script)
    conn.commit()
    conn.close()


@pytest.fixture()
def stack(tmp_path):
    db_path = tmp_path / "shop.db"
    _build_db(db_path)
    manager = ConnectionManager()
    manager.add_source(DataSourceConfig(name="shop", url=f"sqlite:///{db_path}"))
    catalog = DataCatalog(tmp_path / "catalog.db")
    knowledge_dir = tmp_path / "knowledge" / "shop"
    knowledge_dir.mkdir(parents=True)
    # Data dictionary: one doc line fills an empty comment, one conflicts with the DB.
    (knowledge_dir / "dictionary.md").write_text(
        "# 词典\n- orders.amount: 订单金额（元）\n- customers.phone: 手机号\n",
        encoding="utf-8",
    )
    surveyor = DataSurveyor(
        manager, catalog, base_dir=tmp_path / "archive", knowledge_dir=tmp_path / "knowledge"
    )
    return surveyor, catalog, db_path


class TestSurveyPipeline:
    def test_survey_archives_catalog_and_files(self, stack):
        surveyor, catalog, _ = stack
        report = surveyor.survey("shop")

        assert report.source == "shop"
        assert report.tables == 3
        assert report.columns == 3 + 4 + 2
        assert report.pending_confirmations == 0  # the only relationship is an explicit FK

        tables = {t["table_name"] for t in catalog.list_tables("shop")}
        assert tables == {"customers", "orders", "tags"}
        columns = catalog.get_table_columns("shop", "", "orders")
        by_name = {c["name"]: c for c in columns or []}
        assert by_name["customer_id"]["semantic_role"] == "foreign_key"
        assert by_name["id"]["semantic_role"] == "primary_key"
        assert by_name["created_at"]["semantic_role"] == "time_dimension"
        assert by_name["amount"]["comment"] == "订单金额（元）"
        assert json.loads(by_name["amount"]["profile_json"])["data_kind"] == "numeric"

        phone = {c["name"]: c for c in catalog.get_table_columns("shop", "", "customers") or []}
        assert phone["phone"]["pii"] is True or phone["phone"]["pii"] == 1

        directory = surveyor.base_dir / "shop"
        data_map = (directory / "data_map.md").read_text(encoding="utf-8")
        assert "## orders" in data_map and "订单金额（元）" in data_map
        handbook = (directory / "query_handbook.md").read_text(encoding="utf-8")
        assert "候选关系" in handbook
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["tables"] == 3 and manifest["source"] == "shop"
        assert not (directory / "pending_confirmations.json").exists()

    def test_confirmed_relationship_survives_resurvey(self, stack):
        surveyor, catalog, _ = stack
        surveyor.survey("shop")
        rel = catalog.list_relationships(source_name="shop", status="candidate")[0]
        assert catalog.set_relationship_status(rel["id"], "confirmed", confirmed_by="tester")

        report = surveyor.survey("shop")
        assert report.pending_confirmations == 0
        statuses = {r["status"] for r in catalog.list_relationships(source_name="shop")}
        assert statuses == {"confirmed"}
        confirmed = catalog.list_relationships(source_name="shop", status="confirmed")[0]
        assert confirmed["confirmed_by"] == "tester"
        # The handbook now renders a JOIN template for the confirmed link.
        handbook = (surveyor.base_dir / "shop" / "query_handbook.md").read_text(encoding="utf-8")
        assert "orders JOIN customers ON orders.customer_id = customers.id" in handbook

    def test_resurvey_reports_added_and_removed_tables(self, stack):
        surveyor, catalog, db_path = stack
        first = surveyor.survey("shop")
        assert first.added_tables == ["customers", "orders", "tags"]

        conn = sqlite3.connect(db_path)
        conn.executescript("DROP TABLE tags; CREATE TABLE coupons (id INTEGER PRIMARY KEY);")
        conn.commit()
        conn.close()

        second = surveyor.survey("shop")
        assert second.removed_tables == ["tags"]
        assert second.added_tables == ["coupons"]
        # History is never deleted: the dropped table stays in the catalog.
        assert "tags" in {t["table_name"] for t in catalog.list_tables("shop")}

    def test_survey_prunes_out_of_scope_tables_left_by_earlier_survey(self, stack):
        surveyor, catalog, _ = stack
        surveyor.survey("shop")
        source_id = catalog.get_source_id("shop")
        # Simulate the earlier bug: rows from another database landed in this source.
        foreign_id = catalog.upsert_table(source_id, "other_db", "stray_table")
        catalog.upsert_column(foreign_id, ColumnMeta(name="id", type="INTEGER"))
        catalog.upsert_relationship(
            source_id,
            ("other_db", "stray_table", ["id"]),
            ("other_db", "stray_table", ["id"]),
            "n:1",
            0.9,
            [{"kind": "naming"}],
        )

        report = surveyor.survey("shop")
        assert any("other_db.stray_table" in t for t in report.pruned_tables)
        remaining = {(t["schema_name"], t["table_name"]) for t in catalog.list_tables("shop")}
        assert ("other_db", "stray_table") not in remaining
        rels = catalog.list_relationships(source_name="shop")
        assert all(rel["src_schema"] != "other_db" for rel in rels)

    def test_scoped_schemas_defaults_to_connection_owner(self, monkeypatch):
        from dawu_agent.data.dialects.generic import GenericAdapter

        adapter = GenericAdapter()
        monkeypatch.setattr(adapter, "default_schema", lambda conn: "smart_data")
        assert adapter.scoped_schemas(object()) == ["smart_data"]
        assert adapter.scoped_schemas(object(), ["a", "b"]) == ["a", "b"]

    def test_mysql_adapter_uses_backticks(self):
        from dawu_agent.data.dialects.mysql import MySQLAdapter

        adapter = MySQLAdapter()
        assert adapter.quote_ident("order") == "`order`"
        assert adapter.qualified_name("smart_data", "t") == "`smart_data`.`t`"


class TestSemanticStore:
    def test_save_resolve_and_sync(self, tmp_path):
        store = SemanticStore(tmp_path / "semantic")
        store.save_metric(
            MetricDefinition(
                name="gmv",
                display_name="成交总额",
                aliases=["GMV", "总成交额"],
                expression="SUM(orders.amount)",
                source="shop",
                grain="order",
            )
        )
        assert (tmp_path / "semantic" / "metrics" / "gmv.yaml").exists()
        assert "source: shop" in (tmp_path / "semantic" / "metrics" / "gmv.yaml").read_text(
            encoding="utf-8"
        )

        unique, _ = store.resolve("总成交额")
        assert unique is not None and unique.name == "gmv"
        exact, _ = store.resolve("gmv")
        assert exact is not None

        catalog = DataCatalog(tmp_path / "catalog.db")
        assert store.sync_to_catalog(catalog) == 1
        assert store.load_metric("gmv").expression == "SUM(orders.amount)"
        assert catalog.list_metrics()[0]["source_name"] == "shop"

    def test_ambiguous_alias_returns_candidates(self, tmp_path):
        store = SemanticStore(tmp_path / "semantic")
        store.save_metric(
            MetricDefinition(
                name="revenue", display_name="收入", aliases=["销售额"], expression="SUM(a)",
                source="s",
            )
        )
        store.save_metric(
            MetricDefinition(
                name="gmv", display_name="GMV", aliases=["销售额"], expression="SUM(b)",
                source="s",
            )
        )
        unique, candidates = store.resolve("销售额")
        assert unique is None
        assert {c.name for c in candidates} == {"revenue", "gmv"}

    def test_invalid_metric_rejected(self, tmp_path):
        store = SemanticStore(tmp_path / "semantic")
        with pytest.raises(MetricValidationError):
            store.save_metric(MetricDefinition(name="", display_name="x", expression="SUM(a)"))
        with pytest.raises(MetricValidationError):
            store.save_metric(MetricDefinition(name="bad", display_name="x", expression="   "))
        # A broken YAML file is skipped by load_metrics instead of raising.
        broken = store.metrics_dir / "broken.yaml"
        broken.write_text("name: broken\nexpression: ''\n", encoding="utf-8")
        assert store.load_metrics() == []
