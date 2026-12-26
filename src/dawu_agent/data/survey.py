"""Offline survey pipeline (链路 A).

Seven steps, in order::

    discover → extract → profile → infer relationships → semantic completion
            → confirmation checkpoint → archive

The confirmation checkpoint never blocks the pipeline: low-confidence
relationships are archived as ``candidate`` (and listed in
``pending_confirmations.json``); a human later promotes them to ``confirmed``
through the CLI (``dawu catalog confirm``) or the catalog API. Only confirmed
relationships drive automatic JOINs in the online pipeline.

Re-running a survey is incremental: table/column metadata is refreshed while
human decisions (confirmed/rejected relationships, PII flags, semantic roles)
survive — the catalog upserts are written to preserve them.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dawu_agent.data.archive import archive_survey
from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.connections import ConnectionManager
from dawu_agent.data.dialects import get_adapter
from dawu_agent.data.dialects.base import DialectAdapter
from dawu_agent.data.profiler import ColumnProfile, profile_table
from dawu_agent.data.relationships import infer_relationships
from dawu_agent.data.semantic import (
    TableSemantics,
    fuse_documentation,
    load_knowledge_snippets,
    tag_table,
)

# Relationships at or above this confidence are archived as confirmed-ready
# (still `candidate` until a human or explicit business rule promotes them);
# below it they land in pending_confirmations.json for review.
_PENDING_THRESHOLD = 0.8


@dataclass
class SurveyReport:
    """Summary of one survey run."""

    source: str
    version: str
    tables: int = 0
    columns: int = 0
    relationships: int = 0
    pending_confirmations: int = 0
    doc_conflicts: list[str] = field(default_factory=list)
    added_tables: list[str] = field(default_factory=list)
    removed_tables: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)


class DataSurveyor:
    """Runs the offline survey for one source at a time."""

    def __init__(
        self,
        manager: ConnectionManager,
        catalog: DataCatalog,
        base_dir: str | Path = "data_catalog",
        knowledge_dir: str | Path = "knowledge",
        sample_rows: int = 5000,
    ) -> None:
        self.manager = manager
        self.catalog = catalog
        self.base_dir = Path(base_dir)
        self.knowledge_dir = Path(knowledge_dir)
        self.sample_rows = int(sample_rows)

    async def survey_async(
        self, source: str, business_names: dict[str, dict[str, str]] | None = None
    ) -> SurveyReport:
        return await asyncio.to_thread(self.survey, source, business_names)

    def survey(
        self, source: str, business_names: dict[str, dict[str, str]] | None = None
    ) -> SurveyReport:
        config = self.manager.get_source(source)
        adapter = get_adapter(_dialect_of(config.url))
        engine = self.manager.get_engine(source)
        version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report = SurveyReport(source=source, version=version)

        with engine.connect() as conn:
            # 1+2. Discover tables and extract their columns.
            tables = adapter.list_tables(conn, include_schemas=config.include_schemas or None)
            for table in tables:
                table.columns = adapter.get_columns(conn, table.schema, table.name)
                table.row_estimate = adapter.row_estimate(conn, table.schema, table.name)
                table.indexes = adapter.get_indexes(conn, table.schema, table.name)

            # 3. Profile (bounded samples only).
            profiles: dict[str, dict[str, ColumnProfile]] = {}
            for table in tables:
                profiles[table.name] = profile_table(conn, adapter, table, self.sample_rows)

            # 4. Infer relationships.
            relationships = infer_relationships(conn, adapter, tables, self.sample_rows)

        # 5. Semantic completion: rules + documentation + optional LLM names.
        semantics: dict[str, TableSemantics] = {}
        for table in tables:
            table_semantics = tag_table(table)
            overrides = (business_names or {}).get(table.name, {})
            for column_name, business_name in overrides.items():
                if column_name in table_semantics.business_names and business_name:
                    table_semantics.business_names[column_name] = business_name
            semantics[table.name] = table_semantics
        snippets = load_knowledge_snippets(self.knowledge_dir, source)
        doc_comments, conflicts = fuse_documentation(tables, snippets)
        for (table_name, column_name), description in doc_comments.items():
            table_semantics = semantics.setdefault(table_name, TableSemantics())
            table_semantics.doc_comments[column_name] = description
            for table in tables:
                if table.name == table_name:
                    for column in table.columns:
                        if column.name == column_name and not column.comment:
                            column.comment = description
        report.doc_conflicts = conflicts

        # 6. Incremental diff against the previous survey (never deletes history).
        previous = {str(t["table_name"]) for t in self.catalog.list_tables(source)}
        current = {t.name for t in tables}
        report.added_tables = sorted(current - previous)
        report.removed_tables = sorted(previous - current)

        # 7. Archive everything (catalog + data map + handbook + manifest).
        manifest = archive_survey(
            self.catalog, source, tables, profiles, semantics, relationships, self.base_dir, version
        )
        directory = self.base_dir / source
        # Pending = still-candidate rows in the catalog; relationships a human
        # already confirmed/rejected keep that status and are not re-prompted.
        pending = [
            {
                "id": rel["id"],
                "src": f"{rel['src_table']}.{rel['src_columns'][0]}",
                "dst": f"{rel['dst_table']}.{rel['dst_columns'][0]}",
                "confidence": rel["confidence"],
                "evidence": rel["evidence"],
            }
            for rel in self.catalog.list_relationships(source_name=source, status="candidate")
            if float(rel["confidence"]) < _PENDING_THRESHOLD
        ]
        pending_path = directory / "pending_confirmations.json"
        if pending:
            pending_path.write_text(
                json.dumps(pending, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        elif pending_path.exists():
            pending_path.unlink()

        report.tables = int(manifest["tables"])
        report.columns = int(manifest["columns"])
        report.relationships = int(manifest["relationships"])
        report.pending_confirmations = len(pending)
        report.files = {
            "data_map": str(directory / "data_map.md"),
            "query_handbook": str(directory / "query_handbook.md"),
            "manifest": str(directory / "manifest.json"),
        }
        return report


def _dialect_of(url: str) -> str:
    return DialectAdapter.dialect_of(url)
