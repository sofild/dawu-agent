"""ClickHouse adapter: system-table row estimates and backtick quoting.

Driver (optional): ``clickhouse-sqlalchemy`` — URLs like
``clickhouse+native://user:pw@host/db``. Without the driver the adapter still
produces correct SQL for the builders; only live introspection needs it.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.generic import GenericAdapter


class ClickHouseAdapter(GenericAdapter):
    name = "clickhouse"

    def quote_ident(self, name: str) -> str:
        return f"`{name}`"

    def row_estimate(self, conn: Connection, schema: str, table: str) -> int | None:
        try:
            database = ":d" if schema else "currentDatabase()"
            params = {"d": schema, "t": table} if schema else {"t": table}
            sql = f"SELECT total_rows FROM system.tables WHERE database = {database} AND name = :t"
            result = conn.execute(text(sql), params).scalar()
            return int(result) if result is not None else None
        except Exception:
            return None

    def _capped_count(self, conn: Connection, schema: str, table: str, cap: int) -> int | None:
        # ClickHouse has no cheap ``LIMIT`` subquery count on huge tables; rely
        # on system.tables estimates instead of scanning.
        return self.row_estimate(conn, schema, table)
