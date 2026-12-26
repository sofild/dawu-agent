"""Dialect adapter abstraction for schema introspection.

A :class:`DialectAdapter` hides engine differences behind one interface so the
survey pipeline, profiler and relationship inference never branch on a
specific database. Adding support for a new database engine means adding a
module in this package and registering it in ``DIALECT_REGISTRY``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.engine import Connection, make_url


@dataclass
class ColumnMeta:
    """One column of a table (physical metadata only; statistics live in the profiler)."""

    name: str
    type: str = ""
    nullable: bool = True
    default: str | None = None
    comment: str = ""
    primary_key: bool = False
    # Populated from explicit FK constraints only (confidence-1.0 evidence).
    foreign_key: dict[str, str] | None = None  # {"ref_schema","ref_table","ref_column"}


@dataclass
class TableMeta:
    """One table or view of a data source."""

    schema: str
    name: str
    kind: str = "table"  # table | view
    comment: str = ""
    row_estimate: int | None = None
    columns: list[ColumnMeta] = field(default_factory=list)
    indexes: list[str] = field(default_factory=list)


class DialectAdapter(ABC):
    """Introspection interface; one implementation per database engine."""

    name: str = "generic"

    # ── Introspection ──────────────────────────────────────────────────

    @abstractmethod
    def list_tables(
        self, conn: Connection, include_schemas: list[str] | None = None
    ) -> list[TableMeta]:
        """List tables and views, optionally restricted to ``include_schemas``."""

    @abstractmethod
    def get_columns(self, conn: Connection, schema: str, table: str) -> list[ColumnMeta]:
        """Return physical column metadata (including PK/FK flags)."""

    def get_indexes(self, conn: Connection, schema: str, table: str) -> list[str]:
        """Return index names for one table (best effort, never fatal)."""
        return []

    def is_introspection_object(self, schema: str, table: str) -> bool:
        """True for read-only system objects that are legitimate SELECT targets
        although the survey never archives them (``sqlite_master``,
        ``information_schema.columns`` ...). The SQL validator skips the
        catalog check for them instead of rejecting the query."""
        return False

    def row_estimate(self, conn: Connection, schema: str, table: str) -> int | None:
        """Estimate the row count without a full scan; None when unknown."""
        return self._capped_count(conn, schema, table, cap=10_001)

    # ── Read-only enforcement (connection level) ───────────────────────

    def read_only_connect_args(self, url: Any) -> dict[str, Any]:
        """Extra ``connect_args`` passed to ``create_engine`` for a read-only source."""
        return {}

    def on_connect(self, dbapi_connection: Any) -> None:
        """Hook executed on every new DBAPI connection (e.g. PRAGMA statements)."""
        return None

    # ── SQL builders ───────────────────────────────────────────────────

    def quote_ident(self, name: str) -> str:
        return f'"{name}"'

    def qualified_name(self, schema: str, table: str) -> str:
        if schema:
            return f"{self.quote_ident(schema)}.{self.quote_ident(table)}"
        return self.quote_ident(table)

    def sample_rows_sql(self, schema: str, table: str, limit: int) -> str:
        return f"SELECT * FROM {self.qualified_name(schema, table)} LIMIT {int(limit)}"

    def _capped_count(self, conn: Connection, schema: str, table: str, cap: int) -> int | None:
        """Count rows with a hard scan cap so a huge table cannot stall the survey."""
        try:
            sql = (
                f"SELECT COUNT(*) FROM (SELECT 1 FROM {self.qualified_name(schema, table)} "
                f"LIMIT {int(cap)}) AS _c"
            )
            return int(conn.exec_driver_sql(sql).scalar() or 0)  # type: ignore[arg-type]
        except Exception:
            return None

    @staticmethod
    def dialect_of(url: str) -> str:
        """Normalize a SQLAlchemy URL to a registry dialect name."""
        try:
            dialect = make_url(url).get_dialect()
            return str(getattr(dialect, "name", "") or dialect.__name__.lower())
        except Exception:
            return ""
