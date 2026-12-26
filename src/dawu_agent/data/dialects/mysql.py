"""MySQL / MariaDB adapter: stats-based row estimates and session-level read-only."""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.generic import GenericAdapter


class MySQLAdapter(GenericAdapter):
    name = "mysql"

    def row_estimate(self, conn: Connection, schema: str, table: str) -> int | None:
        try:
            result = conn.execute(
                text(
                    "SELECT TABLE_ROWS FROM information_schema.TABLES "
                    "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = :t"
                ),
                {"t": table},
            ).scalar()
            return int(result) if result is not None else None
        except Exception:
            return self._capped_count(conn, schema, table, cap=10_001)

    def read_only_connect_args(self, url: Any) -> dict[str, Any]:
        return {"init_command": "SET SESSION TRANSACTION READ ONLY"}
