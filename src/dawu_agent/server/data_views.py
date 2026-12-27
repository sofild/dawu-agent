"""JSON-safe views over the data subsystem for the Web workbench."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dawu_agent.config.loader import Settings
    from dawu_agent.data.context import DataSubsystem

_REL_STATUSES = {"", "candidate", "confirmed", "rejected"}
_MUTABLE_REL_STATUSES = {"confirmed", "rejected"}
_KNOWLEDGE_SUFFIXES = {".md", ".txt"}


def _load_json(value: Any, default: Any) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, ValueError):
        return default


def _serialize_table(table: dict[str, Any]) -> dict[str, Any]:
    item = dict(table)
    item["row_estimate"] = item.get("row_estimate")
    return item


def _serialize_metric(metric: Any) -> dict[str, Any]:
    if hasattr(metric, "to_dict"):
        return dict(metric.to_dict())
    item = dict(metric)
    for key in ("aliases", "filters", "dimensions"):
        item[key] = _load_json(item.get(key), [])
    return item


def _serialize_run(run: dict[str, Any], source_names: dict[int, str]) -> dict[str, Any]:
    item = dict(run)
    item["result_summary"] = _load_json(item.get("result_summary"), {})
    source_id = item.get("source_id")
    item["source_name"] = source_names.get(int(source_id), "") if source_id is not None else ""
    return item


def _serialize_gap(gap: dict[str, Any], source_names: dict[int, str]) -> dict[str, Any]:
    item = dict(gap)
    source_id = item.get("source_id")
    item["source_name"] = source_names.get(int(source_id), "") if source_id is not None else ""
    return item


def _serialize_relationship(rel: dict[str, Any]) -> dict[str, Any]:
    item = dict(rel)
    for key in ("src_columns", "dst_columns", "evidence"):
        item[key] = _load_json(item.get(key), [])
    return item


def _list_knowledge_docs(settings: Settings) -> list[dict[str, Any]]:
    root = Path(settings.data.knowledge_dir)
    if not root.exists() or not root.is_dir():
        return []
    docs: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _KNOWLEDGE_SUFFIXES:
            continue
        try:
            rel = path.relative_to(root)
            stat = path.stat()
        except (OSError, ValueError):
            continue
        parts = rel.parts
        source = parts[0] if len(parts) > 1 else "shared"
        docs.append(
            {
                "source": source,
                "path": rel.as_posix(),
                "name": path.name,
                "size_bytes": stat.st_size,
                "updated_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(timespec="seconds"),
            }
        )
    return docs


def _sources_overview(subsystem: DataSubsystem) -> list[dict[str, Any]]:
    manager_sources = {str(s["name"]): s for s in subsystem.manager.list_sources()}
    catalog_sources = {str(s["name"]): s for s in subsystem.catalog.list_sources()}
    merged: dict[str, dict[str, Any]] = {}
    for name in sorted(set(manager_sources) | set(catalog_sources)):
        live = manager_sources.get(name, {})
        archived = catalog_sources.get(name, {})
        tables = subsystem.catalog.list_tables(name)
        merged[name] = {
            "name": name,
            "dialect": live.get("dialect") or archived.get("dialect") or "",
            "url_masked": live.get("url") or archived.get("url_masked") or "",
            "description": live.get("description") or archived.get("description") or "",
            "read_only": bool(
                live.get("read_only", bool(archived.get("read_only", 1)))
            ),
            "surveyed_at": archived.get("surveyed_at") or "",
            "table_count": len(tables),
            "configured": name in manager_sources,
        }
    return list(merged.values())


def build_overview(subsystem: DataSubsystem, settings: Settings) -> dict[str, Any]:
    """Everything the data-assets overview needs in one payload."""
    sources = _sources_overview(subsystem)
    source_names = {
        int(s["id"]): str(s["name"]) for s in subsystem.catalog.list_sources() if s.get("id")
    }
    metrics = [_serialize_metric(m) for m in subsystem.semantic.load_metrics()]
    pending = [
        _serialize_relationship(rel)
        for rel in subsystem.catalog.list_relationships(status="candidate")
    ]
    all_relationships = {
        status: len(subsystem.catalog.list_relationships(status=status))
        for status in ("candidate", "confirmed", "rejected")
    }
    recent_runs = [
        _serialize_run(run, source_names)
        for run in subsystem.catalog.list_query_runs(limit=20)
    ]
    gaps = [
        _serialize_gap(gap, source_names)
        for gap in subsystem.catalog.list_data_gaps()
    ]
    knowledge_docs = _list_knowledge_docs(settings)
    total_tables = sum(source["table_count"] for source in sources)
    return {
        "sources": sources,
        "metrics": metrics,
        "pending_relationships": pending,
        "relationship_counts": all_relationships,
        "recent_runs": recent_runs,
        "data_gaps": gaps,
        "knowledge_docs": knowledge_docs,
        "stats": {
            "sources": len(sources),
            "tables": total_tables,
            "metrics": len(metrics),
            "pending_relationships": all_relationships["candidate"],
            "confirmed_relationships": all_relationships["confirmed"],
            "query_runs": len(recent_runs),
            "data_gaps": len(gaps),
            "knowledge_docs": len(knowledge_docs),
        },
    }


def get_source_tables(subsystem: DataSubsystem, source: str) -> list[dict[str, Any]] | None:
    known = {str(s["name"]) for s in subsystem.manager.list_sources()}
    known.update(str(s["name"]) for s in subsystem.catalog.list_sources())
    if source not in known:
        return None
    return [_serialize_table(table) for table in subsystem.catalog.list_tables(source)]


def get_table_detail(
    subsystem: DataSubsystem, source: str, schema: str, table: str
) -> dict[str, Any] | None:
    columns = subsystem.catalog.get_table_columns(source, schema, table)
    if columns is None:
        return None
    serialized = []
    for column in columns:
        item = dict(column)
        item["primary_key"] = bool(item.get("primary_key"))
        item["nullable"] = bool(item.get("nullable"))
        item["pii"] = bool(item.get("pii"))
        item["foreign_key"] = _load_json(item.get("foreign_key"), None)
        item["profile_json"] = _load_json(item.get("profile_json"), None)
        serialized.append(item)
    return {"source": source, "schema": schema, "table": table, "columns": serialized}


def list_relationships(subsystem: DataSubsystem, status: str = "") -> list[dict[str, Any]]:
    if status not in _REL_STATUSES:
        raise ValueError(f"invalid relationship status: {status}")
    return [
        _serialize_relationship(rel)
        for rel in subsystem.catalog.list_relationships(status=status)
    ]


def update_relationship(subsystem: DataSubsystem, rel_id: int, status: str) -> bool:
    if status not in _MUTABLE_REL_STATUSES:
        raise ValueError(f"invalid relationship status: {status}")
    if rel_id <= 0:
        return False
    return bool(subsystem.catalog.set_relationship_status(rel_id, status, confirmed_by="web"))
