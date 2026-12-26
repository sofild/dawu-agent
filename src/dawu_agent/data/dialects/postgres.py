"""PostgreSQL adapter: planner-based row estimates and connection-level read-only."""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.generic import GenericAdapter


class PostgresAdapter(GenericAdapter):
    name = "postgresql"

    def row_estimate(self, conn: Connection, schema: str, table: str) -> int | None:
        try:
            result = conn.execute(
                text(
                    "SELECT c.reltuples::bigint FROM pg_class c "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = :s AND c.relname = :t"
                ),
                {"s": schema or "public", "t": table},
            ).scalar()
            return int(result) if result is not None else None
        except Exception:
            return self._capped_count(conn, schema, table, cap=10_001)

    def read_only_connect_args(self, url: Any) -> dict[str, Any]:
        return {"options": "-c default_transaction_read_only=on"}
