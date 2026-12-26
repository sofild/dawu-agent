"""Relationship inference: find how tables link together, with evidence.

Four evidence routes, cheapest and most reliable first:

1. **Explicit FK** (confidence 1.0) — declared foreign keys from the adapter.
2. **Naming convention** (0.55–0.70) — ``customer_id`` / ``customer_no`` /
   ``customer_code`` columns pointing at a ``customers`` table (singular/plural
   and snake/camel normalization included).
3. **Value containment** (+boost, capped at 0.85) — sampled distinct values of
   the source column must appear in the target column; boosts naming matches.
4. **Cardinality ratio** — refines ``rel_type`` between ``n:1`` and ``1:1``.

Nothing here guesses silently: every candidate carries its evidence list and
a confidence; only human-confirmed relationships ever drive automatic JOINs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.base import DialectAdapter, TableMeta

_NAME_SUFFIXES = ("_id", "_no", "_code", "_cd", "_key", "id", "no", "code")
_CONTAINMENT_THRESHOLD = 0.90
_CONTAINMENT_SAMPLE = 500


@dataclass
class RelationshipCandidate:
    """One inferred table link with its evidence trail."""

    src_schema: str
    src_table: str
    src_columns: list[str]
    dst_schema: str
    dst_table: str
    dst_columns: list[str]
    rel_type: str = "n:1"
    confidence: float = 0.0
    evidence: list[dict[str, Any]] = field(default_factory=list)

    def key(self) -> tuple[Any, ...]:
        return (
            self.src_schema,
            self.src_table,
            tuple(self.src_columns),
            self.dst_schema,
            self.dst_table,
            tuple(self.dst_columns),
        )


def infer_relationships(
    conn: Connection,
    adapter: DialectAdapter,
    tables: list[TableMeta],
    sample_rows: int = 5000,
) -> list[RelationshipCandidate]:
    """Infer relationships for one source; returns deduplicated candidates."""
    by_normalized: dict[str, TableMeta] = {}
    for table in tables:
        by_normalized.setdefault(_normalize(table.name), table)

    candidates: list[RelationshipCandidate] = []
    for table in tables:
        candidates.extend(_explicit_fks(table))
        candidates.extend(_naming_candidates(table, by_normalized))

    # Value containment + cardinality refinement on sampled data.
    for candidate in candidates:
        _refine_with_values(conn, adapter, candidate, sample_rows)

    deduped: dict[tuple[Any, ...], RelationshipCandidate] = {}
    for candidate in candidates:
        existing = deduped.get(candidate.key())
        if existing is None or candidate.confidence > existing.confidence:
            deduped[candidate.key()] = candidate
    return sorted(deduped.values(), key=lambda c: c.confidence, reverse=True)


# ── Route 1: explicit foreign keys ─────────────────────────────────────────

def _explicit_fks(table: TableMeta) -> list[RelationshipCandidate]:
    out: list[RelationshipCandidate] = []
    for column in table.columns:
        fk = column.foreign_key
        if not fk or not fk.get("ref_table"):
            continue
        out.append(
            RelationshipCandidate(
                src_schema=table.schema,
                src_table=table.name,
                src_columns=[column.name],
                dst_schema=str(fk.get("ref_schema") or ""),
                dst_table=str(fk["ref_table"]),
                dst_columns=[str(fk.get("ref_column") or "id")],
                confidence=1.0,
                evidence=[{"kind": "explicit_fk"}],
            )
        )
    return out


# ── Route 2: naming conventions ────────────────────────────────────────────

def _naming_candidates(
    table: TableMeta, by_normalized: dict[str, TableMeta]
) -> list[RelationshipCandidate]:
    out: list[RelationshipCandidate] = []
    for column in table.columns:
        base = _column_base(column.name)
        if not base or base == _normalize(table.name):
            continue
        target = by_normalized.get(base)
        # Also allow "customer" (col) → "customers" (table) via singularization.
        if target is None:
            for normalized, meta in by_normalized.items():
                if normalized.rstrip("s") == base or base.startswith(normalized):
                    target = meta
                    break
        if target is None or target.name == table.name:
            continue
        dst_column = _match_target_column(target, column.name)
        if dst_column is None:
            continue
        confidence = 0.55
        boosts = []
        if dst_column.primary_key:
            confidence += 0.15
            boosts.append("references_primary_key")
        if column.primary_key:
            confidence = max(confidence - 0.2, 0.35)  # PK→PK link is unusual
        out.append(
            RelationshipCandidate(
                src_schema=table.schema,
                src_table=table.name,
                src_columns=[column.name],
                dst_schema=target.schema,
                dst_table=target.name,
                dst_columns=[dst_column.name],
                confidence=round(min(confidence, 0.7), 2),
                evidence=[{"kind": "naming", "pattern": f"{column.name} -> {target.name}"}]
                + [{"kind": b} for b in boosts],
            )
        )
    return out


def _match_target_column(target: TableMeta, source_column: str) -> Any:
    """Pick the most plausible target column: same name > PK > first column."""
    for column in target.columns:
        if column.name == source_column:
            return column
    for column in target.columns:
        if column.primary_key:
            return column
    return target.columns[0] if target.columns else None


# ── Routes 3+4: value containment and cardinality ──────────────────────────

def _refine_with_values(
    conn: Connection, adapter: DialectAdapter, candidate: RelationshipCandidate, sample_rows: int
) -> None:
    src_col = candidate.src_columns[0]
    dst_col = candidate.dst_columns[0]
    try:
        src_values = _sample_values(
            conn, adapter, candidate.src_schema, candidate.src_table, src_col, sample_rows
        )
        dst_values = _sample_values(
            conn, adapter, candidate.dst_schema, candidate.dst_table, dst_col, sample_rows
        )
    except Exception:
        return
    src_set = {v for v in src_values if v is not None}
    dst_set = {v for v in dst_values if v is not None}
    if not src_set or not dst_set:
        return

    contained = len(src_set & dst_set) / len(src_set)
    candidate.evidence.append({"kind": "value_containment", "rate": round(contained, 3)})
    if candidate.confidence >= 1.0:
        # Declared FK: the schema is authoritative, sampling cannot demote it.
        return
    if contained < _CONTAINMENT_THRESHOLD:
        # Values do not line up: distrust the naming match.
        candidate.confidence = round(max(candidate.confidence - 0.3, 0.1), 2)
        return
    candidate.confidence = round(min(candidate.confidence + 0.15 * contained, 0.85), 2)

    # Cardinality ratio refines n:1 vs 1:1 (sample-based, advisory only).
    if len(src_set) >= 20:
        ratio = len(src_set) / len(dst_set)
        candidate.evidence.append({"kind": "cardinality", "ratio": round(ratio, 2)})
        if 0.9 <= ratio <= 1.1 and contained > 0.98:
            candidate.rel_type = "1:1"


def _sample_values(
    conn: Connection,
    adapter: DialectAdapter,
    schema: str,
    table: str,
    column: str,
    sample_rows: int,
) -> list[Any]:
    sql = (
        f"SELECT DISTINCT {adapter.quote_ident(column)} AS v "
        f"FROM {adapter.qualified_name(schema, table)} "
        f"WHERE {adapter.quote_ident(column)} IS NOT NULL "
        f"LIMIT {int(min(sample_rows, _CONTAINMENT_SAMPLE))}"
    )
    return [row[0] for row in conn.exec_driver_sql(sql).fetchall()]


# ── Name normalization helpers ─────────────────────────────────────────────

def _normalize(name: str) -> str:
    normalized = name.lower().strip()
    for separator in ("-", " "):
        normalized = normalized.replace(separator, "_")
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized


def _column_base(column_name: str) -> str:
    """``customer_id`` → ``customer``; ``id`` → ``''`` (no signal)."""
    name = _normalize(column_name)
    for suffix in _NAME_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)].rstrip("_")
    return ""
