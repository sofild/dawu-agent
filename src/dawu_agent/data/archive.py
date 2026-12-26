"""Archive: persist survey products and render the human-readable data map.

One survey run produces four things, all under ``<base_dir>/<source>/``:

- catalog rows (tables/columns/profiles/relationships) — the queryable truth
- ``data_map.md`` — what tables exist, their columns, roles and links
- ``query_handbook.md`` — confirmed relationships rendered as join templates
  plus the verified queries known so far
- ``manifest.json`` — version snapshot used by incremental re-surveys
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.dialects.base import TableMeta
from dawu_agent.data.profiler import ColumnProfile
from dawu_agent.data.relationships import RelationshipCandidate
from dawu_agent.data.semantic import TableSemantics


def archive_survey(
    catalog: DataCatalog,
    source_name: str,
    tables: list[TableMeta],
    profiles: dict[str, dict[str, ColumnProfile]],
    semantics: dict[str, TableSemantics],
    relationships: list[RelationshipCandidate],
    base_dir: str | Path,
    version: str = "",
) -> dict[str, Any]:
    """Write every survey product; returns the manifest."""
    source_id = catalog.get_source_id(source_name) or catalog.ensure_source(source_name)
    version = version or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    for table in tables:
        table_id = catalog.upsert_table(
            source_id,
            table.schema,
            table.name,
            kind=table.kind,
            comment=table.comment,
            row_estimate=table.row_estimate,
            surveyed_version=version,
        )
        table_semantics = semantics.get(table.name, TableSemantics())
        table_profiles = profiles.get(table.name, {})
        for column in table.columns:
            catalog.upsert_column(
                table_id,
                column,
                profile=table_profiles.get(column.name).to_dict()
                if table_profiles.get(column.name)
                else None,
                semantic_role=table_semantics.roles.get(column.name, ""),
                pii=table_semantics.pii.get(column.name, False),
            )

    for candidate in relationships:
        catalog.upsert_relationship(
            source_id,
            (candidate.src_schema, candidate.src_table, candidate.src_columns),
            (candidate.dst_schema, candidate.dst_table, candidate.dst_columns),
            candidate.rel_type,
            candidate.confidence,
            candidate.evidence,
            status="candidate",
        )

    catalog.mark_surveyed(source_name)

    directory = Path(base_dir) / source_name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data_map.md").write_text(
        _render_data_map(source_name, tables, semantics, profiles, relationships),
        encoding="utf-8",
    )
    (directory / "query_handbook.md").write_text(
        _render_query_handbook(source_name, relationships, catalog), encoding="utf-8"
    )

    pending = [c for c in relationships if c.confidence < 0.8]
    manifest = {
        "source": source_name,
        "version": version,
        "surveyed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tables": len(tables),
        "columns": sum(len(t.columns) for t in tables),
        "relationships": len(relationships),
        "pending_confirmations": len(pending),
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    catalog.record_survey_version(source_id, version, manifest)
    return manifest


def _render_data_map(
    source: str,
    tables: list[TableMeta],
    semantics: dict[str, TableSemantics],
    profiles: dict[str, dict[str, ColumnProfile]],
    relationships: list[RelationshipCandidate],
) -> str:
    lines = [f"# 数据地图 — {source}", ""]
    lines.append(f"共 {len(tables)} 张表，{len(relationships)} 条关系线索。")
    lines.append("")
    for table in sorted(tables, key=lambda t: t.name):
        rows = f"，约 {table.row_estimate} 行" if table.row_estimate is not None else ""
        comment = f"（{table.comment}）" if table.comment else ""
        lines.append(f"## {table.schema + '.' if table.schema else ''}{table.name}{comment}{rows}")
        lines.append("")
        lines.append("| 列 | 类型 | 角色 | 空值率 | 唯一 | 备注 |")
        lines.append("|---|---|---|---|---|---|")
        table_semantics = semantics.get(table.name, TableSemantics())
        table_profiles = profiles.get(table.name, {})
        for column in table.columns:
            role = table_semantics.roles.get(column.name, "attribute")
            profile = table_profiles.get(column.name)
            null_rate = (
                f"{profile.null_rate:.0%}"
                if profile and profile.null_rate is not None
                else "-"
            )
            unique = "✓" if profile and profile.is_unique else ""
            note = column.comment or table_semantics.doc_comments.get(column.name, "")
            pii = " 🔒PII" if table_semantics.pii.get(column.name) else ""
            lines.append(
                f"| {column.name} | {column.type} | {role}{pii} | {null_rate} | {unique} | {note} |"
            )
        linked = [
            f"{r.src_table}.{r.src_columns[0]} → {r.dst_table}.{r.dst_columns[0]}"
            f" ({r.confidence:.2f})"
            for r in relationships
            if r.src_table == table.name or r.dst_table == table.name
        ]
        if linked:
            lines.append("")
            lines.append("关系线索：" + "；".join(linked))
        lines.append("")
    lines.append("> 置信度 < 0.8 的关系为候选，需人工确认后才会用于自动 JOIN。")
    return "\n".join(lines)


def _render_query_handbook(
    source: str,
    relationships: list[RelationshipCandidate],
    catalog: DataCatalog,
) -> str:
    lines = [f"# 查询手册 — {source}", ""]
    lines.append("## 可用 JOIN 模板（仅列出已确认关系）")
    lines.append("")
    confirmed = catalog.list_relationships(source_name=source, status="confirmed")
    if not confirmed:
        lines.append("_暂无已确认关系；候选关系请先用 `catalog confirm` 确认。_")
    for rel in confirmed:
        src = f"{rel['src_schema'] + '.' if rel['src_schema'] else ''}{rel['src_table']}"
        dst = f"{rel['dst_schema'] + '.' if rel['dst_schema'] else ''}{rel['dst_table']}"
        lines.append(
            f"- {src} JOIN {dst} ON {src}.{rel['src_columns'][0]} = {dst}.{rel['dst_columns'][0]}"
        )
    lines.append("")
    lines.append("## 候选关系（待确认）")
    lines.append("")
    candidates = catalog.list_relationships(source_name=source, status="candidate")
    for rel in candidates:
        lines.append(
            f"- [{rel['id']}] {rel['src_table']}.{rel['src_columns'][0]} → "
            f"{rel['dst_table']}.{rel['dst_columns'][0]} "
            f"(置信度 {rel['confidence']:.2f}，证据："
            + ", ".join(str(e.get("kind")) for e in rel["evidence"])
            + ")"
        )
    return "\n".join(lines)
