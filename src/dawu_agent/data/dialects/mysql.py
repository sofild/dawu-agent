"""MySQL / MariaDB adapter: stats-based row estimates and session-level read-only."""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.generic import GenericAdapter


class MySQLAdapter(GenericAdapter):
    name = "mysql"

    def quote_ident(self, name: str) -> str:
        # MySQL rejects ANSI double quotes unless ANSI_QUOTES is enabled
        # (default sql_mode has no ANSI_QUOTES), so profiling/sampling must
        # use backticks.
        return f"`{name}`"

    def default_schema(self, conn: Connection) -> str:
        # The database name in the SQLAlchemy URL (e.g. .../smart_data); one
        # MySQL server hosts many databases but a source owns only its own.
        return str(super().default_schema(conn) or "")

    def row_estimate(self, conn: Connection, schema: str, table: str) -> int | None:
        try:
            result = conn.execute(
                text(
                    "SELECT TABLE_ROWS FROM information_schema.TABLES "
                    "WHERE TABLE_SCHEMA = :s AND TABLE_NAME = :t"
                ),
                {"s": schema or self.default_schema(conn), "t": table},
            ).scalar()
            return int(result) if result is not None else None
        except Exception:
            return self._capped_count(conn, schema, table, cap=10_001)

    def read_only_connect_args(self, url: Any) -> dict[str, Any]:
        return {"init_command": "SET SESSION TRANSACTION READ ONLY"}
