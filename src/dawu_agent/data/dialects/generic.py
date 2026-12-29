"""Generic dialect adapter built on SQLAlchemy's inspector.

Works out of the box for SQLite, MySQL/MariaDB, PostgreSQL and DuckDB (via
``duckdb-engine``). Engine-specific adapters subclass this to override row
estimates and read-only enforcement.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import inspect
from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.base import ColumnMeta, DialectAdapter, TableMeta

# Schemas that never contain user data; skipped when no include list is given.
# Compared case-insensitively (Oracle reports uppercase names, MySQL lowercase).
SYSTEM_SCHEMAS: frozenset[str] = frozenset({
    "information_schema", "pg_catalog", "pg_toast", "performance_schema",
    "mysql", "sys", "system",
    "db_owner", "db_securityadmin", "db_accessadmin", "db_backupoperator", "db_ddladmin",
    "db_datareader", "db_datawriter", "db_denydatareader", "db_denydatawriter", "guest",
    "xs$null", "mdsys", "ctxsys", "olapsys", "xdb",
})


class GenericAdapter(DialectAdapter):
    """Inspector-based fallback implementation for any SQLAlchemy dialect."""

    name = "generic"

    def is_introspection_object(self, schema: str, table: str) -> bool:
        return schema.lower() in SYSTEM_SCHEMAS

    def list_tables(
        self, conn: Connection, include_schemas: list[str] | None = None
    ) -> list[TableMeta]:
        inspector = inspect(conn)
        schemas = self._resolve_schemas(inspector, include_schemas)
        tables: list[TableMeta] = []
        for schema in schemas:
            for name in inspector.get_table_names(schema=schema):
                if name.startswith("sqlite_"):
                    continue
                tables.append(
                    TableMeta(
                        schema=schema or "",
                        name=name,
                        kind="table",
                        comment=self._table_comment(inspector, schema, name),
                    )
                )
            try:
                for name in inspector.get_view_names(schema=schema):
                    tables.append(TableMeta(schema=schema or "", name=name, kind="view"))
            except Exception:
                pass  # some dialects do not expose views; that is fine
        return tables

    def get_columns(self, conn: Connection, schema: str, table: str) -> list[ColumnMeta]:
        inspector = inspect(conn)
        schema = schema or None  # "" means default schema; SQLAlchemy wants None
        pk_cols = self._pk_columns(inspector, schema, table)
        fk_by_col = self._fk_by_column(inspector, schema, table)
        columns: list[ColumnMeta] = []
        for col in inspector.get_columns(table, schema=schema):
            name = str(col.get("name", ""))
            columns.append(
                ColumnMeta(
                    name=name,
                    type=str(col.get("type", "")),
                    nullable=bool(col.get("nullable", True)),
                    default=self._render_default(col.get("default")),
                    comment=str(col.get("comment") or ""),
                    primary_key=name in pk_cols,
                    foreign_key=fk_by_col.get(name),
                )
            )
        return columns

    def get_indexes(self, conn: Connection, schema: str, table: str) -> list[str]:
        try:
            inspector = inspect(conn)
            return sorted(
                str(ix.get("name"))
                for ix in inspector.get_indexes(table, schema=schema or None)
                if ix.get("name")
            )
        except Exception:
            return []

    # ── Helpers ────────────────────────────────────────────────────────

    def _resolve_schemas(
        self, inspector: Any, include_schemas: list[str] | None
    ) -> list[str | None]:
        if include_schemas:
            return list(include_schemas)
        default = str(inspector.default_schema_name or "")
        if default and default.lower() not in SYSTEM_SCHEMAS:
            return [default]
        try:
            schemas = [
                s for s in inspector.get_schema_names() if s.lower() not in SYSTEM_SCHEMAS
            ]
            return schemas or [None]
        except Exception:
            # Dialects without schema support (e.g. SQLite) only have the default schema.
            return [None]

    def default_schema(self, conn: Connection) -> str:
        """The database/schema this connection belongs to (empty when unknown).

        Used as the default survey scope: on MySQL one server hosts many
        databases, and a source declared as ``.../smart_data`` must not pull in
        every database's tables. SQLite normalizes to ``""`` (single implicit DB).
        """
        try:
            return str(inspect(conn).default_schema_name or "")
        except Exception:
            return ""

    def scoped_schemas(
        self, conn: Connection, include_schemas: list[str] | None = None
    ) -> list[str]:
        """Schemas a survey should cover for this connection.

        Explicit ``include_schemas`` wins; otherwise restrict to the connection's
        own default database/schema (falling back to all non-system schemas only
        when the dialect has no meaningful default, e.g. PostgreSQL with ``public``).
        """
        if include_schemas:
            return [str(s) for s in include_schemas]
        default = self.default_schema(conn)
        if default and default.lower() not in SYSTEM_SCHEMAS:
            return [default]
        try:
            schemas = [
                s for s in inspect(conn).get_schema_names()
                if s.lower() not in SYSTEM_SCHEMAS
            ]
            return schemas
        except Exception:
            return []

    @staticmethod
    def _table_comment(inspector: Any, schema: str | None, table: str) -> str:
        try:
            return str(
                inspector.get_table_comment(table, schema=schema or None).get("text") or ""
            )
        except Exception:
            return ""

    @staticmethod
    def _pk_columns(inspector: Any, schema: str | None, table: str) -> set[str]:
        try:
            pk = inspector.get_pk_constraint(table, schema=schema)
            return {str(c) for c in pk.get("constrained_columns", [])}
        except Exception:
            return set()

    @staticmethod
    def _fk_by_column(inspector: Any, schema: str | None, table: str) -> dict[str, dict[str, str]]:
        by_col: dict[str, dict[str, str]] = {}
        try:
            for fk in inspector.get_foreign_keys(table, schema=schema):
                referred = fk.get("referred_columns") or []
                constrained = fk.get("constrained_columns") or []
                for src, dst in zip(constrained, referred, strict=False):
                    by_col[str(src)] = {
                        "ref_schema": str(fk.get("referred_schema") or schema or ""),
                        "ref_table": str(fk.get("referred_table") or ""),
                        "ref_column": str(dst),
                    }
        except Exception:
            pass
        return by_col

    @staticmethod
    def _render_default(default: Any) -> str | None:
        if default is None:
            return None
        return str(default)
