"""SQL Server adapter: ``TOP`` sampling, bracket quoting and partition-based estimates.

Driver (optional): ``pyodbc`` — URLs like ``mssql+pyodbc://user:pw@dsn``.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.generic import GenericAdapter


class MSSQLAdapter(GenericAdapter):
    name = "mssql"

    def quote_ident(self, name: str) -> str:
        return f"[{name}]"

    def sample_rows_sql(self, schema: str, table: str, limit: int) -> str:
        return f"SELECT TOP {int(limit)} * FROM {self.qualified_name(schema, table)}"

    def row_estimate(self, conn: Connection, schema: str, table: str) -> int | None:
        try:
            result = conn.execute(
                text(
                    "SELECT SUM(p.rows) FROM sys.partitions p "
                    "JOIN sys.tables t ON t.object_id = p.object_id "
                    "JOIN sys.schemas s ON s.schema_id = t.schema_id "
                    "WHERE t.name = :t AND (:s IS NULL OR s.name = :s) "
                    "AND p.index_id IN (0, 1)"
                ),
                {"t": table, "s": schema or None},
            ).scalar()
            return int(result) if result is not None else None
        except Exception:
            return None

    def _capped_count(self, conn: Connection, schema: str, table: str, cap: int) -> int | None:
        try:
            inner = f"SELECT TOP {int(cap)} 1 FROM {self.qualified_name(schema, table)}"
            sql = f"SELECT COUNT(*) FROM ({inner}) AS _c"
            return int(conn.exec_driver_sql(sql).scalar() or 0)  # type: ignore[arg-type]
        except Exception:
            return None
