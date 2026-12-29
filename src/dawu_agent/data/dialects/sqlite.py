"""SQLite adapter: single default schema plus ``PRAGMA query_only`` enforcement."""

from __future__ import annotations

from typing import Any

from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.base import TableMeta
from dawu_agent.data.dialects.generic import GenericAdapter


class SQLiteAdapter(GenericAdapter):
    name = "sqlite"

    # Schema catalog and table-valued PRAGMA functions: read-only, never archived.
    SYSTEM_TABLES = frozenset(
        {"sqlite_master", "sqlite_schema", "sqlite_temp_master", "sqlite_temp_schema"}
    )

    def is_introspection_object(self, schema: str, table: str) -> bool:
        name = table.lower()
        if name in self.SYSTEM_TABLES or name.startswith("pragma_"):
            return True
        return super().is_introspection_object(schema, table)

    def default_schema(self, conn: Connection) -> str:
        # SQLite's only schema ("main") is implicit and never needs qualifying.
        return ""

    def scoped_schemas(
        self, conn: Connection, include_schemas: list[str] | None = None
    ) -> list[str]:
        if include_schemas:
            return [str(s) for s in include_schemas]
        # list_tables normalizes SQLite schemas to "", so the scope set matches that.
        return [""]

    def list_tables(
        self, conn: Connection, include_schemas: list[str] | None = None
    ) -> list[TableMeta]:
        # SQLite has no real schemas; "main" is implicit and never needs
        # qualifying, so it is normalized to "" (matches how users refer to tables).
        tables = super().list_tables(conn, include_schemas=None)
        for table in tables:
            table.schema = ""
        return tables

    @staticmethod
    def _fk_by_column(
        inspector: Any, schema: str | None, table: str
    ) -> dict[str, dict[str, str]]:
        fks = GenericAdapter._fk_by_column(inspector, schema, table)
        for fk in fks.values():
            if fk.get("ref_schema") == "main":
                fk["ref_schema"] = ""
        return fks

    def on_connect(self, dbapi_connection: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA query_only = ON")
        finally:
            cursor.close()
