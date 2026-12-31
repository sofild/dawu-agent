"""Entity mapping (P4-1): turn a business entity name into its coded keys.

Most evaluation questions name an entity ("某某大学") while the fact tables
store a numeric/string code (``XXDM`` / ``upload_domain``). Discovering that
mapping by trial-and-error SQL costs many turns, so the mapping is written
down once as a YAML asset under ``<semantic_dir>/entities/<name>.yaml``:

    name: school
    source: smart_data
    display_name: 高校
    keywords: [大学, 学院]
    lookup:
      source: smart_data
      table: DATA_D68__XXGK
      name_columns: [XXMC]
      value_columns: {school_code: XXDM, upload_domain: upload_domain}

:class:`EntityResolver` reads one dictionary lookup table through the
read-only executor (guarded, budgeted, ledgered) and matches the name that
appears in the question. Nothing here hardcodes a specific entity name or
code: the knowledge lives in the YAML assets, the code stays generic.

Optional ``fallback_lookups`` enrich missing keys from a bridge table::

    fallback_lookups:
      - table: XXSF_DIC
        join_on: XXDM          # column matched against the primary lookup value
        match_value: school_code
        value_columns: {upload_domain: XXDMFULL}
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Dictionary tables are small (a few thousand rows); the cap keeps the lookup
# bounded while still covering every school in the archive.
_DEFAULT_ROW_CAP = 5000


@dataclass
class EntityMapping:
    """One entity dictionary: name columns → coded value columns."""

    name: str
    source: str = ""
    display_name: str = ""
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    lookup: dict[str, Any] = field(default_factory=dict)
    fallback_lookups: list[dict[str, Any]] = field(default_factory=list)
    row_limit: int = _DEFAULT_ROW_CAP

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "display_name": self.display_name,
            "description": self.description,
            "keywords": self.keywords,
            "lookup": self.lookup,
            "fallback_lookups": self.fallback_lookups,
            "row_limit": self.row_limit,
        }


@dataclass
class EntityResolution:
    """Resolved entity: matched display name plus placeholder variables."""

    mapping: str
    name: str
    values: dict[str, Any] = field(default_factory=dict)
    candidates: list[str] = field(default_factory=list)
    source: str = ""
    sql: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mapping": self.mapping,
            "name": self.name,
            "values": self.values,
            "candidates": self.candidates,
            "source": self.source or None,
            "sql": self.sql,
        }


class EntityResolver:
    """Resolve an entity mentioned in a question via archived dictionary tables."""

    def __init__(self, executor: Any, entities_dir: str | Path) -> None:
        self.executor = executor
        self.entities_dir = Path(entities_dir)
        self._rows_cache: dict[tuple[str, str, int], list[dict[str, Any]]] = {}

    # ── Mapping assets ─────────────────────────────────────────────────

    def mappings(self) -> list[EntityMapping]:
        if not self.entities_dir.exists():
            return []
        result: list[EntityMapping] = []
        for path in sorted(self.entities_dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                mapping = self._parse(data)
            except (yaml.YAMLError, ValueError, OSError) as e:  # noqa: BLE001
                logger.warning("entities.bad_mapping", extra={"path": str(path), "error": str(e)})
                continue
            if mapping is not None:
                result.append(mapping)
        return result

    def mapping(self, name: str) -> EntityMapping | None:
        if not name:
            return None
        return next((m for m in self.mappings() if m.name == name), None)

    @staticmethod
    def _parse(data: Any) -> EntityMapping | None:
        if not isinstance(data, dict):
            return None
        name = str(data.get("name", "") or "").strip()
        lookup = data.get("lookup")
        if not name or not isinstance(lookup, dict) or not lookup.get("table"):
            return None
        try:
            row_limit = int(data.get("row_limit") or _DEFAULT_ROW_CAP)
        except (TypeError, ValueError):
            row_limit = _DEFAULT_ROW_CAP
        return EntityMapping(
            name=name,
            source=str(data.get("source", "") or ""),
            display_name=str(data.get("display_name", "") or ""),
            description=str(data.get("description", "") or ""),
            keywords=[str(k) for k in data.get("keywords") or [] if str(k).strip()],
            lookup=lookup,
            fallback_lookups=[
                item for item in data.get("fallback_lookups") or [] if isinstance(item, dict)
            ],
            row_limit=row_limit if row_limit > 0 else _DEFAULT_ROW_CAP,
        )

    # ── Resolution ─────────────────────────────────────────────────────

    async def resolve(
        self, question: str, mapping_name: str = "", source: str = ""
    ) -> EntityResolution | None:
        """Match a dictionary row whose name appears in ``question``.

        Only mappings relevant to the question are queried: an explicit
        ``mapping_name`` wins, otherwise the mapping keyword must appear in the
        question (or the mapping declares no keywords).
        """
        text = (question or "").strip()
        if not text:
            return None
        for mapping in self.mappings():
            if mapping_name and mapping.name != mapping_name:
                continue
            if source and mapping.source and mapping.source != source:
                continue
            if not mapping_name and mapping.keywords and not any(
                k in text for k in mapping.keywords
            ):
                continue
            resolved = await self._resolve_with(mapping, text)
            if resolved is not None:
                return resolved
        return None

    async def known_values(self, mapping_name: str) -> set[str]:
        """Every coded value the mapping's dictionary knows (R1 guard input)."""
        mapping = self.mapping(mapping_name)
        if mapping is None:
            return set()
        prepared = self._lookup_sql(mapping)
        if prepared is None:
            return set()
        lookup_source, sql, selected, _names, value_columns = prepared
        rows = await self._lookup_rows(lookup_source, sql, tuple(selected))
        values: set[str] = set()
        for row in rows:
            for column in value_columns.values():
                value = row.get(column)
                if value not in (None, ""):
                    values.add(str(value))
        return values

    def _lookup_sql(  # noqa: C901 - straightforward assembly
        self, mapping: EntityMapping
    ) -> tuple[str, str, list[str], list[str], dict[str, str]] | None:
        """(source, sql, selected columns, name columns, value columns) for one mapping."""
        lookup = mapping.lookup
        lookup_source = str(lookup.get("source") or mapping.source or "")
        table = str(lookup.get("table") or "")
        name_columns = [str(c) for c in lookup.get("name_columns") or []]
        value_columns = {
            str(k): str(v) for k, v in (lookup.get("value_columns") or {}).items() if v
        }
        if not table or not name_columns or not value_columns:
            return None
        selected = self._dedupe([*name_columns, *value_columns.values()])
        sql = (
            f"SELECT DISTINCT {', '.join(selected)} FROM {table} "
            f"WHERE {name_columns[0]} IS NOT NULL LIMIT {mapping.row_limit}"
        )
        return lookup_source, sql, selected, name_columns, value_columns

    async def _resolve_with(
        self, mapping: EntityMapping, question: str
    ) -> EntityResolution | None:
        prepared = self._lookup_sql(mapping)
        if prepared is None:
            return None
        lookup_source, sql, selected, name_columns, value_columns = prepared
        rows = await self._lookup_rows(lookup_source, sql, tuple(selected))
        if not rows:
            return None

        best: tuple[int, dict[str, Any], str] | None = None
        names: set[str] = set()
        for row in rows:
            matched_name = ""
            for column in name_columns:
                value = str(row.get(column) or "").strip()
                if len(value) >= 2:
                    names.add(value)
                    if value in question and (not matched_name or len(value) > len(matched_name)):
                        matched_name = value
            if not matched_name:
                continue
            values = {key: row.get(column) for key, column in value_columns.items()}
            values = {key: value for key, value in values.items() if value is not None}
            if len(values) < len(value_columns):
                values = await self._enrich(mapping, values, lookup_source)
            score = len(matched_name)
            if best is None or score > best[0]:
                best = (score, values, matched_name)
        if best is None:
            return None
        _, values, matched_name = best
        values = {**values, "entity_name": matched_name}
        candidates = sorted(n for n in names if n in question)
        return EntityResolution(
            mapping=mapping.name,
            name=matched_name,
            values=values,
            candidates=candidates or [matched_name],
            source=lookup_source,
            sql=sql,
        )

    async def _enrich(
        self, mapping: EntityMapping, values: dict[str, Any], source: str
    ) -> dict[str, Any]:
        """Fill missing value keys from configured bridge tables."""
        for fallback in mapping.fallback_lookups:
            table = str(fallback.get("table") or "")
            join_on = str(fallback.get("join_on") or "")
            match_value = str(fallback.get("match_value") or "")
            columns = {
                str(k): str(v) for k, v in (fallback.get("value_columns") or {}).items() if v
            }
            missing = [key for key in columns if key not in values]
            probe = values.get(match_value) if match_value else next(iter(values.values()), None)
            if not table or not join_on or probe is None or not missing:
                continue
            select = self._dedupe([join_on, *[columns[k] for k in missing]])
            literal = str(probe).replace("'", "''")
            sql = (
                f"SELECT DISTINCT {', '.join(select)} FROM {table} "
                f"WHERE {join_on} = '{literal}' LIMIT 5"
            )
            outcome = await self.executor.execute_async(source, sql)
            if outcome.ok and outcome.rows:
                row = outcome.rows[0]
                for key in missing:
                    value = row.get(columns[key])
                    if value is not None:
                        values[key] = value
        return values

    async def _lookup_rows(
        self, source: str, sql: str, selected: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        """Run one dictionary lookup, caching rows per (source, select, sql)."""
        key = (source, ",".join(selected), hash(sql))
        if key in self._rows_cache:
            return self._rows_cache[key]
        outcome = await self.executor.execute_async(source, sql)
        rows = list(outcome.rows) if outcome.ok and outcome.rows else []
        self._rows_cache[key] = rows
        return rows

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        seen: list[str] = []
        for item in items:
            if item not in seen:
                seen.append(item)
        return seen
