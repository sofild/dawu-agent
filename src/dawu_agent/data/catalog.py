"""SQLite asset catalog — the L3 data-context layer.

Stores everything the survey pipeline learns about external data sources so
later questions reuse archived context instead of re-exploring DDL:

- data_sources / table_assets / column_assets — physical structure + profiles
- relationships — inferred table links with confidence and confirmation state
- entities / metrics — semantic layer (metrics synced from YAML; see semantic_store)
- verified_queries — previously validated question→SQL pairs for reuse
- query_runs — ledger of every executed query (audit + cost tracking)
- data_gaps — questions that could not be answered and why
- survey_versions — manifest snapshots for incremental re-surveys

The catalog is plain ``sqlite3`` (no ORM) with per-call connections. Search
uses LIKE over names and comments — portable across SQLite builds, no FTS5
dependency (catalogs stay small enough that LIKE is the right trade-off).
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dawu_agent.data.dialects.base import ColumnMeta

_SCHEMA = """
CREATE TABLE IF NOT EXISTS data_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    dialect TEXT,
    url_masked TEXT,
    description TEXT DEFAULT '',
    read_only INTEGER DEFAULT 1,
    surveyed_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS table_assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL,
    schema_name TEXT DEFAULT '',
    table_name TEXT NOT NULL,
    kind TEXT DEFAULT 'table',
    comment TEXT DEFAULT '',
    row_estimate INTEGER,
    grain TEXT DEFAULT '',
    freshness TEXT DEFAULT '',
    quality_score REAL,
    surveyed_version TEXT DEFAULT '',
    UNIQUE(source_id, schema_name, table_name)
);
CREATE TABLE IF NOT EXISTS column_assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    table_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    type TEXT DEFAULT '',
    nullable INTEGER DEFAULT 1,
    default_value TEXT,
    comment TEXT DEFAULT '',
    primary_key INTEGER DEFAULT 0,
    foreign_key TEXT,
    profile_json TEXT,
    semantic_role TEXT DEFAULT '',
    pii INTEGER DEFAULT 0,
    UNIQUE(table_id, name)
);
CREATE TABLE IF NOT EXISTS relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL,
    src_schema TEXT DEFAULT '',
    src_table TEXT NOT NULL,
    src_columns TEXT NOT NULL,
    dst_schema TEXT DEFAULT '',
    dst_table TEXT NOT NULL,
    dst_columns TEXT NOT NULL,
    rel_type TEXT DEFAULT 'n:1',
    confidence REAL DEFAULT 0,
    evidence TEXT DEFAULT '[]',
    status TEXT DEFAULT 'candidate',
    cross_source INTEGER DEFAULT 0,
    confirmed_by TEXT DEFAULT '',
    confirmed_at TEXT
);
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL,
    business_name TEXT NOT NULL,
    physical_tables TEXT DEFAULT '[]',
    aliases TEXT DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    display_name TEXT DEFAULT '',
    aliases TEXT DEFAULT '[]',
    expression TEXT DEFAULT '',
    filters TEXT DEFAULT '[]',
    dimensions TEXT DEFAULT '[]',
    grain TEXT DEFAULT '',
    owner TEXT DEFAULT '',
    version INTEGER DEFAULT 1,
    source_name TEXT DEFAULT '',
    source_yaml TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS verified_queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER,
    question TEXT NOT NULL,
    intent_json TEXT DEFAULT '{}',
    sql TEXT NOT NULL,
    dialect TEXT DEFAULT '',
    checks TEXT DEFAULT '[]',
    status TEXT DEFAULT 'verified',
    last_validated_at TEXT,
    use_count INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS query_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER,
    sql_hash TEXT,
    sql TEXT,
    status TEXT,
    rows INTEGER DEFAULT 0,
    latency_ms INTEGER DEFAULT 0,
    result_summary TEXT DEFAULT '{}',
    error TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS data_gaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER,
    request TEXT NOT NULL,
    missing TEXT DEFAULT '',
    action TEXT DEFAULT '',
    status TEXT DEFAULT 'open',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS survey_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL,
    version TEXT NOT NULL,
    manifest_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cross_source_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_a TEXT NOT NULL,
    table_a TEXT NOT NULL,
    columns_a TEXT NOT NULL,
    source_b TEXT NOT NULL,
    table_b TEXT NOT NULL,
    columns_b TEXT NOT NULL,
    note TEXT DEFAULT '',
    status TEXT DEFAULT 'confirmed',
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _loads(value: Any) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


# Columns added after the first release; applied to existing catalog DBs so
# an upgrade never requires deleting the archive.
_ADDED_COLUMNS: dict[str, list[str]] = {
    "metrics": ["source_name"],
}


def _migrate(conn: sqlite3.Connection) -> None:
    for table, columns in _ADDED_COLUMNS.items():
        present = {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for column in columns:
            if column not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT DEFAULT ''")


class DataCatalog:
    """CRUD + search over the data-asset catalog."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.executescript(_SCHEMA)
            _migrate(conn)
            conn.commit()
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ── Sources ────────────────────────────────────────────────────────

    def ensure_source(
        self,
        name: str,
        dialect: str = "",
        url_masked: str = "",
        description: str = "",
        read_only: bool = True,
    ) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM data_sources WHERE name = ?", (name,)).fetchone()
            if row:
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO data_sources(name, dialect, url_masked, description, "
                "read_only, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (name, dialect, url_masked, description, int(read_only), _now()),
            )
            return int(cur.lastrowid)

    def get_source_id(self, name: str) -> int | None:
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM data_sources WHERE name = ?", (name,)).fetchone()
            return int(row["id"]) if row else None

    def update_source_meta(
        self,
        name: str,
        dialect: str = "",
        url_masked: str = "",
        description: str = "",
        read_only: bool = True,
    ) -> None:
        """Backfill dialect/url/description for an existing source row.

        Earlier ``record_query_run`` calls could register a bare source row
        (empty metadata) before the connection was ever confirmed; a later
        successful connect or ``catalog sync-sources`` repairs it here.
        """
        with self._connect() as conn:
            conn.execute(
                "UPDATE data_sources SET dialect = ?, url_masked = ?, description = ?, "
                "read_only = ? WHERE name = ?",
                (dialect, url_masked, description, int(read_only), name),
            )

    def mark_surveyed(self, name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE data_sources SET surveyed_at = ? WHERE name = ?", (_now(), name)
            )

    def list_sources(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM data_sources ORDER BY name").fetchall()
            return [dict(r) for r in rows]

    def _source_id_or_create(self, source_name: str) -> int | None:
        """Resolve a source name, registering a bare source row on first write."""
        if not source_name:
            return None
        return self.get_source_id(source_name) or self.ensure_source(source_name)

    # ── Tables & columns ───────────────────────────────────────────────

    def upsert_table(
        self,
        source_id: int,
        schema: str,
        table: str,
        kind: str = "table",
        comment: str = "",
        row_estimate: int | None = None,
        surveyed_version: str = "",
    ) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM table_assets WHERE source_id = ? AND schema_name = ? "
                "AND table_name = ?",
                (source_id, schema, table),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE table_assets SET kind = ?, comment = ?, row_estimate = ?, "
                    "surveyed_version = ? WHERE id = ?",
                    (kind, comment, row_estimate, surveyed_version, int(row["id"])),
                )
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO table_assets(source_id, schema_name, table_name, kind, comment, "
                "row_estimate, surveyed_version) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (source_id, schema, table, kind, comment, row_estimate, surveyed_version),
            )
            return int(cur.lastrowid)

    def upsert_column(
        self,
        table_id: int,
        column: ColumnMeta,
        profile: dict[str, Any] | None = None,
        semantic_role: str = "",
        pii: bool = False,
    ) -> None:
        profile_json = json.dumps(profile, ensure_ascii=False) if profile else None
        foreign_key = (
            json.dumps(column.foreign_key, ensure_ascii=False) if column.foreign_key else None
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO column_assets(table_id, name, type, nullable, default_value,
                                          comment, primary_key, foreign_key, profile_json,
                                          semantic_role, pii)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(table_id, name) DO UPDATE SET
                    type = excluded.type,
                    nullable = excluded.nullable,
                    default_value = excluded.default_value,
                    comment = excluded.comment,
                    primary_key = excluded.primary_key,
                    foreign_key = COALESCE(excluded.foreign_key, column_assets.foreign_key),
                    profile_json = COALESCE(excluded.profile_json, column_assets.profile_json),
                    semantic_role = CASE WHEN excluded.semantic_role != ''
                                         THEN excluded.semantic_role
                                         ELSE column_assets.semantic_role END,
                    pii = CASE WHEN excluded.pii = 1 THEN 1 ELSE column_assets.pii END
                """,
                (
                    table_id,
                    column.name,
                    column.type,
                    int(column.nullable),
                    column.default,
                    column.comment,
                    int(column.primary_key),
                    foreign_key,
                    profile_json,
                    semantic_role,
                    int(pii),
                ),
            )

    def delete_table(self, table_id: int) -> None:
        """Delete one archived table with its columns and any relationship touching it.

        Used only by :meth:`DataSurveyor._prune_out_of_scope` to drop rows that
        were archived under the wrong source from an over-broad survey.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT source_id, schema_name, table_name FROM table_assets WHERE id = ?",
                (table_id,),
            ).fetchone()
            if not row:
                return
            schema = str(row["schema_name"] or "")
            name = str(row["table_name"])
            conn.execute(
                "DELETE FROM relationships WHERE source_id = ? AND "
                "((src_schema = ? AND src_table = ?) OR (dst_schema = ? AND dst_table = ?))",
                (int(row["source_id"]), schema, name, schema, name),
            )
            conn.execute("DELETE FROM column_assets WHERE table_id = ?", (table_id,))
            conn.execute("DELETE FROM table_assets WHERE id = ?", (table_id,))

    def delete_relationships_outside_schemas(self, source_name: str, schemas: set[str]) -> int:
        """Delete relationships whose either side is outside ``schemas``; returns count."""
        source_id = self.get_source_id(source_name)
        if source_id is None:
            return 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, src_schema, dst_schema FROM relationships WHERE source_id = ?",
                (source_id,),
            ).fetchall()
            stale = [
                int(r["id"])
                for r in rows
                if str(r["src_schema"] or "") not in schemas
                or str(r["dst_schema"] or "") not in schemas
            ]
            for rel_id in stale:
                conn.execute("DELETE FROM relationships WHERE id = ?", (rel_id,))
            return len(stale)

    def list_tables(self, source_name: str) -> list[dict[str, Any]]:
        source_id = self.get_source_id(source_name)
        if source_id is None:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM table_assets WHERE source_id = ? ORDER BY schema_name, table_name",
                (source_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_table_columns_any_schema(
        self, source_name: str, table: str
    ) -> list[dict[str, Any]] | None:
        """Columns of ``table`` in the source's default schema (first schema owning it).

        MySQL sources archive tables under their database name (``schema_name`` =
        e.g. ``smart_data``) while users write unqualified ``FROM table``; the
        resolver falls back to this lookup when the query has no schema prefix.
        """
        source_id = self.get_source_id(source_name)
        if source_id is None:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM table_assets WHERE source_id = ? AND table_name = ? "
                "ORDER BY CASE WHEN schema_name = '' THEN 1 ELSE 0 END LIMIT 1",
                (source_id, table),
            ).fetchone()
            if not row:
                return None
            cols = conn.execute(
                "SELECT * FROM column_assets WHERE table_id = ? ORDER BY id", (int(row["id"]),)
            ).fetchall()
            return [dict(c) for c in cols]

    def get_table_columns(
        self, source_name: str, schema: str, table: str
    ) -> list[dict[str, Any]] | None:
        """Columns of one table; None signals 'table not in catalog' (used by SQLGuard)."""
        source_id = self.get_source_id(source_name)
        if source_id is None:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM table_assets WHERE source_id = ? AND schema_name = ? "
                "AND table_name = ?",
                (source_id, schema, table),
            ).fetchone()
            if not row:
                return None
            cols = conn.execute(
                "SELECT * FROM column_assets WHERE table_id = ? ORDER BY id", (int(row["id"]),)
            ).fetchall()
            return [dict(c) for c in cols]

    def pii_column_names(self, source_name: str, tables: Iterable[str]) -> set[str]:
        """Names of PII-flagged columns across ``tables`` (any schema) of one source."""
        source_id = self.get_source_id(source_name)
        if source_id is None or not tables:
            return set()
        placeholders = ", ".join("?" for _ in tables)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT c.name FROM column_assets c JOIN table_assets t ON c.table_id = t.id "
                f"WHERE t.source_id = ? AND t.table_name IN ({placeholders}) AND c.pii = 1",
                (source_id, *tables),
            ).fetchall()
        return {str(r["name"]) for r in rows}

    def set_column_pii(self, source_name: str, table: str, column: str, pii: bool) -> bool:
        """Flag (or unflag) one archived column as PII; returns True when a row changed."""
        source_id = self.get_source_id(source_name)
        if source_id is None:
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE column_assets SET pii = ? WHERE name = ? AND table_id IN "
                "(SELECT id FROM table_assets WHERE source_id = ? AND table_name = ?)",
                (1 if pii else 0, column, source_id, table),
            )
            return bool(cur.rowcount)

    # ── Cross-source links (P5): the registered bridge between two data sources ──

    def add_cross_source_link(
        self,
        source_a: str,
        table_a: str,
        columns_a: list[str],
        source_b: str,
        table_b: str,
        columns_b: list[str],
        note: str = "",
        status: str = "confirmed",
    ) -> int:
        """Register (or update) ``a.table_a(columns_a) ↔ b.table_b(columns_b)``; returns id."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM cross_source_links WHERE source_a = ? AND table_a = ? "
                "AND columns_a = ? AND source_b = ? AND table_b = ? AND columns_b = ?",
                (
                    source_a,
                    table_a,
                    json.dumps(columns_a),
                    source_b,
                    table_b,
                    json.dumps(columns_b),
                ),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE cross_source_links SET note = ?, status = ? WHERE id = ?",
                    (note, status, int(existing["id"])),
                )
                return int(existing["id"])
            cur = conn.execute(
                "INSERT INTO cross_source_links (source_a, table_a, columns_a, source_b, "
                "table_b, columns_b, note, status, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    source_a,
                    table_a,
                    json.dumps(columns_a),
                    source_b,
                    table_b,
                    json.dumps(columns_b),
                    note,
                    status,
                    _now(),
                ),
            )
            return int(cur.lastrowid or 0)

    def list_cross_source_links(self, source: str = "", status: str = "") -> list[dict[str, Any]]:
        """Links touching ``source`` (either side); every ``status`` when empty."""
        clauses, params = [], []
        if source:
            clauses.append("(source_a = ? OR source_b = ?)")
            params.extend([source, source])
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM cross_source_links{where}", params).fetchall()
        links = []
        for row in rows:
            link = dict(row)
            link["columns_a"] = _loads(link["columns_a"]) or []
            link["columns_b"] = _loads(link["columns_b"]) or []
            links.append(link)
        return links

    # ── Snapshots (P5): version the catalog so a bad survey/confirmation can be undone ──

    @property
    def snapshots_dir(self) -> Path:
        return self.path.parent / f"{self.path.name}.snapshots"

    def snapshot(self, label: str = "manual") -> Path:
        """Copy the catalog DB into ``<name>.snapshots/<utc-stamp>-<label>.db``."""
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_label = re.sub(r"[^\w.-]+", "_", label).strip("_") or "manual"
        target = self.snapshots_dir / f"{stamp}-{safe_label}.db"
        shutil.copy2(self.path, target)
        return target

    def list_snapshots(self) -> list[dict[str, Any]]:
        """Newest first: ``name``, ``label``, ``path``, ``size_bytes``, ``created_at``."""
        if not self.snapshots_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for file in sorted(self.snapshots_dir.glob("*.db"), reverse=True):
            stamp, _, label = file.stem.partition("-")
            entries.append(
                {
                    "name": file.name,
                    "label": label or file.stem,
                    "path": str(file),
                    "size_bytes": file.stat().st_size,
                    "created_at": stamp,
                }
            )
        return entries

    def rollback(self, name: str) -> Path:
        """Restore a snapshot by file name (or absolute path); the current catalog
        is snapshotted first as ``pre-rollback`` so nothing is lost."""
        target = Path(name) if Path(name).is_file() else self.snapshots_dir / name
        if not target.is_file():
            raise FileNotFoundError(f"snapshot not found: {name}")
        if self.path.exists():
            self.snapshot("pre-rollback")
        shutil.copy2(target, self.path)
        return target

    def search(self, keyword: str, source_name: str = "") -> list[dict[str, Any]]:
        """LIKE search over table/column names and comments."""
        term = f"%{keyword.strip()}%"
        clauses = [
            "t.table_name LIKE ?",
            "t.comment LIKE ?",
            "c.name LIKE ?",
            "c.comment LIKE ?",
        ]
        params: list[Any] = [term, term, term, term]
        if source_name:
            source_id = self.get_source_id(source_name)
            if source_id is None:
                return []
            clauses.append("t.source_id = ?")
            params.append(source_id)
        sql = (
            "SELECT DISTINCT t.schema_name, t.table_name, t.comment AS table_comment, "
            "c.name AS column_name, c.comment AS column_comment, c.semantic_role, c.pii "
            "FROM table_assets t LEFT JOIN column_assets c ON c.table_id = t.id WHERE "
            + " OR ".join(clauses)
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def suggest_tables(
        self, source_name: str, name: str, limit: int = 5
    ) -> list[str]:
        """Closest archived table names to a (usually mistyped) ``name``."""
        import difflib

        needle = (name or "").strip().lower()
        if not needle:
            return []
        tables = self.list_tables(source_name)
        names = [str(t["table_name"]) for t in tables]
        scored: list[tuple[float, str]] = []
        for candidate in names:
            low = candidate.lower()
            score = difflib.SequenceMatcher(None, needle, low).ratio()
            if needle in low or low in needle:
                score = max(score, 0.9)
            scored.append((score, candidate))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [candidate for score, candidate in scored[:limit] if score >= 0.35]

    def table_brief(
        self,
        source_name: str = "",
        keyword: str = "",
        max_tables: int = 40,
        max_columns: int = 6,
    ) -> list[dict[str, Any]]:
        """Compact per-table digest: name + comment + core columns.

        Columns are ranked so PK/FK/semantic_role/time columns and columns whose
        name or comment matches ``keyword`` come first; at most 6 are kept so a
        whole source digest stays a few KB instead of dumping every column.
        """
        source_id = self.get_source_id(source_name) if source_name else None
        if source_name and source_id is None:
            return []
        needle = keyword.strip().lower()
        with self._connect() as conn:
            params: list[Any] = []
            where = ""
            if source_id is not None:
                where = " WHERE t.source_id = ?"
                params.append(source_id)
            if needle:
                like = f"%{needle}%"
                clause = (
                    "t.table_name LIKE ? OR t.comment LIKE ? OR EXISTS ("
                    "SELECT 1 FROM column_assets c2 WHERE c2.table_id = t.id AND "
                    "(c2.name LIKE ? OR c2.comment LIKE ?))"
                )
                where = (where + " AND (" + clause + ")") if where else " WHERE (" + clause + ")"
                params.extend([like, like, like, like])
            tables = conn.execute(
                "SELECT t.id, t.schema_name, t.table_name, t.comment, t.row_estimate "
                f"FROM table_assets t{where} ORDER BY t.table_name LIMIT ?",
                (*params, max(1, int(max_tables))),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for table in tables:
                cols = conn.execute(
                    "SELECT name, comment, semantic_role, primary_key, foreign_key "
                    "FROM column_assets WHERE table_id = ? ORDER BY id",
                    (int(table["id"]),),
                ).fetchall()
                ranked = sorted(
                    cols,
                    key=lambda c: (
                        0
                        if needle
                        and (
                            needle in str(c["name"]).lower()
                            or needle in str(c["comment"] or "").lower()
                        )
                        else 1,
                        0 if c["primary_key"] or c["foreign_key"] else 1,
                        0 if c["semantic_role"] in ("dimension", "time_dimension") else 1,
                        len(str(c["comment"] or "")) == 0,
                    ),
                )
                core = []
                for c in ranked[: max(0, int(max_columns))]:
                    comment = str(c["comment"] or "")
                    core.append(f"{c['name']} {comment}".strip() if comment else str(c["name"]))
                out.append(
                    {
                        "schema": table["schema_name"] or "",
                        "table": table["table_name"],
                        "comment": table["comment"] or "",
                        "columns": core,
                        "column_count": len(cols),
                        "row_estimate": table["row_estimate"],
                    }
                )
            return out

    def graph_expand(self, source_name: str, schema: str, table: str) -> list[dict[str, Any]]:
        """One-hop expansion over relationships of one table."""
        rels = self.list_relationships(source_name=source_name)
        key = (schema or "", table)
        out: list[dict[str, Any]] = []
        for rel in rels:
            src = (rel["src_schema"] or "", rel["src_table"])
            dst = (rel["dst_schema"] or "", rel["dst_table"])
            if key in (src, dst):
                out.append(rel)
        return out

    # ── Relationships ──────────────────────────────────────────────────

    def upsert_relationship(
        self,
        source_id: int,
        src: tuple[str, str, list[str]],
        dst: tuple[str, str, list[str]],
        rel_type: str,
        confidence: float,
        evidence: list[dict[str, Any]],
        status: str = "candidate",
        cross_source: bool = False,
    ) -> int:
        src_cols = json.dumps(src[2])
        dst_cols = json.dumps(dst[2])
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, status FROM relationships WHERE source_id = ? AND src_schema = ? "
                "AND src_table = ? AND src_columns = ? AND dst_schema = ? AND dst_table = ? "
                "AND dst_columns = ?",
                (source_id, src[0], src[1], src_cols, dst[0], dst[1], dst_cols),
            ).fetchone()
            if row:
                # Keep human decisions: never silently overwrite confirmed/rejected.
                if row["status"] == "candidate":
                    conn.execute(
                        "UPDATE relationships SET rel_type = ?, confidence = ?, evidence = ? "
                        "WHERE id = ?",
                        (
                            rel_type,
                            confidence,
                            json.dumps(evidence, ensure_ascii=False),
                            int(row["id"]),
                        ),
                    )
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO relationships(source_id, src_schema, src_table, src_columns, "
                "dst_schema, dst_table, dst_columns, rel_type, confidence, evidence, "
                "status, cross_source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    source_id,
                    src[0],
                    src[1],
                    src_cols,
                    dst[0],
                    dst[1],
                    dst_cols,
                    rel_type,
                    confidence,
                    json.dumps(evidence, ensure_ascii=False),
                    status,
                    int(cross_source),
                ),
            )
            return int(cur.lastrowid)

    def list_relationships(
        self, source_name: str = "", status: str = ""
    ) -> list[dict[str, Any]]:
        clauses = ""
        params: list[Any] = []
        if source_name:
            source_id = self.get_source_id(source_name)
            if source_id is None:
                return []
            clauses = "WHERE r.source_id = ?"
            params.append(source_id)
        if status:
            clauses += " AND " if clauses else "WHERE "
            clauses += "r.status = ?"
            params.append(status)
        sql = (
            "SELECT r.*, s.name AS source_name FROM relationships r "
            "JOIN data_sources s ON s.id = r.source_id " + clauses + " ORDER BY r.confidence DESC"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                for key in ("src_columns", "dst_columns", "evidence"):
                    item[key] = _loads(item.get(key))
                result.append(item)
            return result

    def set_relationship_status(self, rel_id: int, status: str, confirmed_by: str = "") -> bool:
        if status not in {"candidate", "confirmed", "rejected"}:
            raise ValueError(f"invalid relationship status: {status}")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE relationships SET status = ?, confirmed_by = ?, confirmed_at = ? "
                "WHERE id = ?",
                (status, confirmed_by, _now(), int(rel_id)),
            )
            return cur.rowcount > 0

    # ── Metrics (synced from the YAML semantic layer) ──────────────────

    def upsert_metric(
        self,
        name: str,
        display_name: str = "",
        aliases: list[str] | None = None,
        expression: str = "",
        filters: list[str] | None = None,
        dimensions: list[str] | None = None,
        grain: str = "",
        owner: str = "",
        version: int = 1,
        source_name: str = "",
        source_yaml: str = "",
    ) -> int:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metrics(name, display_name, aliases, expression, filters, dimensions,
                                    grain, owner, version, source_name, source_yaml)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    display_name = excluded.display_name, aliases = excluded.aliases,
                    expression = excluded.expression, filters = excluded.filters,
                    dimensions = excluded.dimensions, grain = excluded.grain,
                    owner = excluded.owner, version = excluded.version,
                    source_name = excluded.source_name, source_yaml = excluded.source_yaml
                """,
                (
                    name,
                    display_name,
                    json.dumps(aliases or [], ensure_ascii=False),
                    expression,
                    json.dumps(filters or [], ensure_ascii=False),
                    json.dumps(dimensions or [], ensure_ascii=False),
                    grain,
                    owner,
                    int(version),
                    source_name,
                    source_yaml,
                ),
            )
            row = conn.execute("SELECT id FROM metrics WHERE name = ?", (name,)).fetchone()
            return int(row["id"])

    def list_metrics(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM metrics ORDER BY name").fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                for key in ("aliases", "filters", "dimensions"):
                    item[key] = _loads(item.get(key))
                result.append(item)
            return result

    def find_metric(self, alias: str) -> list[dict[str, Any]]:
        """Metrics matching a name or alias (exact, case-insensitive)."""
        needle = alias.strip().lower()
        out: list[dict[str, Any]] = []
        for metric in self.list_metrics():
            names = [metric["name"].lower()]
            names += [str(a).lower() for a in (metric["aliases"] or [])]
            if needle in names:
                out.append(metric)
        return out

    # ── Verified queries ───────────────────────────────────────────────

    def add_verified_query(
        self,
        question: str,
        sql: str,
        source_name: str = "",
        dialect: str = "",
        intent: dict[str, Any] | None = None,
        checks: list[dict[str, Any]] | None = None,
        status: str = "verified",
    ) -> int:
        source_id = self._source_id_or_create(source_name) if source_name else None
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO verified_queries(source_id, question, intent_json, sql, dialect, "
                "checks, status, last_validated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    source_id,
                    question,
                    json.dumps(intent or {}, ensure_ascii=False),
                    sql,
                    dialect,
                    json.dumps(checks or [], ensure_ascii=False),
                    status,
                    _now(),
                ),
            )
            return int(cur.lastrowid)

    def find_similar_queries(self, question: str, source_name: str = "") -> list[dict[str, Any]]:
        """Lexical similarity over stored questions (CJK-aware, adequate at catalog scale)."""
        target = _tokens(question)
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in self._all_verified(source_name):
            words = _tokens(str(row["question"]))
            union = target | words
            score = len(target & words) / len(union) if union else 0.0
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [{**row, "similarity": round(score, 3)} for score, row in scored[:5]]

    def _all_verified(self, source_name: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if source_name:
                source_id = self.get_source_id(source_name)
                if source_id is None:
                    return []
                rows = conn.execute(
                    "SELECT * FROM verified_queries WHERE source_id = ? AND status = 'verified'",
                    (source_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM verified_queries WHERE status = 'verified'"
                ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["intent_json"] = _loads(item.get("intent_json"))
                item["checks"] = _loads(item.get("checks"))
                result.append(item)
            return result

    def increment_query_use(self, query_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE verified_queries SET use_count = use_count + 1 WHERE id = ?",
                (int(query_id),),
            )

    # ── Query ledger ───────────────────────────────────────────────────

    def record_query_run(
        self,
        source: str,
        sql: str,
        status: str,
        rows: int = 0,
        latency_ms: int = 0,
        error: str = "",
        summary: dict[str, Any] | None = None,
    ) -> int:
        source_id = self._source_id_or_create(source) if source else None
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO query_runs(source_id, sql_hash, sql, status, rows, latency_ms, "
                "result_summary, error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    source_id,
                    _sql_hash(sql),
                    sql,
                    status,
                    int(rows),
                    int(latency_ms),
                    json.dumps(summary or {}, ensure_ascii=False),
                    error,
                    _now(),
                ),
            )
            return int(cur.lastrowid)

    def list_query_runs(self, source_name: str = "", limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if source_name:
                source_id = self.get_source_id(source_name)
                if source_id is None:
                    return []
                rows = conn.execute(
                    "SELECT * FROM query_runs WHERE source_id = ? ORDER BY id DESC LIMIT ?",
                    (source_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM query_runs ORDER BY id DESC LIMIT ?", (int(limit),)
                ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["result_summary"] = _loads(item.get("result_summary"))
                result.append(item)
            return result

    def get_query_run(self, run_id: int) -> dict[str, Any] | None:
        """One ledger row with its source name resolved (None if unknown)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT q.*, s.name AS source_name FROM query_runs q "
                "LEFT JOIN data_sources s ON s.id = q.source_id WHERE q.id = ?",
                (int(run_id),),
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["result_summary"] = _loads(item.get("result_summary"))
            return item

    # ── Data gaps ──────────────────────────────────────────────────────

    def add_data_gap(
        self,
        request: str,
        source_name: str = "",
        missing: str = "",
        action: str = "",
    ) -> int:
        source_id = self._source_id_or_create(source_name) if source_name else None
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO data_gaps(source_id, request, missing, action, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (source_id, request, missing, action, _now()),
            )
            gap_id = int(cur.lastrowid)
            _ = gap_id
            return gap_id

    def list_data_gaps(self, source_name: str = "", status: str = "") -> list[dict[str, Any]]:
        clauses = ""
        params: list[Any] = []
        if source_name:
            source_id = self.get_source_id(source_name)
            if source_id is None:
                return []
            clauses = "WHERE source_id = ?"
            params.append(source_id)
        if status:
            clauses += " AND " if clauses else "WHERE "
            clauses += "status = ?"
            status_value = status
            params.append(status_value)
        sql = "SELECT * FROM data_gaps " + clauses + " ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    # ── Survey versions ────────────────────────────────────────────────

    def record_survey_version(
        self, source_id: int, version: str, manifest: dict[str, Any]
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO survey_versions(source_id, version, manifest_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (int(source_id), version, json.dumps(manifest, ensure_ascii=False), _now()),
            )
            return int(cur.lastrowid)


def _sql_hash(sql: str) -> str:
    import hashlib

    return hashlib.sha1(sql.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


def _tokens(text: str) -> set[str]:
    """Whitespace words + CJK character bigrams (Chinese has no spaces to split on)."""
    normalized = text.lower()
    tokens = set(normalized.split())
    compact = "".join(normalized.split())
    tokens.update(compact[i : i + 2] for i in range(len(compact) - 1))
    return tokens
