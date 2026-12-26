"""Oracle adapter: ``FETCH FIRST`` sampling and optimizer-statistics row estimates.

Driver (optional): ``oracledb`` — URLs like ``oracle+oracledb://user:pw@host/?service_name=XE``.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.generic import GenericAdapter


class OracleAdapter(GenericAdapter):
    name = "oracle"

    def sample_rows_sql(self, schema: str, table: str, limit: int) -> str:
        return (
            f"SELECT * FROM {self.qualified_name(schema, table)} "
            f"FETCH FIRST {int(limit)} ROWS ONLY"
        )

    def row_estimate(self, conn: Connection, schema: str, table: str) -> int | None:
        try:
            result = conn.execute(
                text(
                    "SELECT num_rows FROM all_tables "
                    "WHERE (:s IS NULL OR owner = :s) AND table_name = :t"
                ),
                {"s": schema or None, "t": table},
            ).scalar()
            return int(result) if result is not None else None
        except Exception:
            return None

    def _capped_count(self, conn: Connection, schema: str, table: str, cap: int) -> int | None:
        try:
            inner = self.sample_rows_sql(schema, table, cap).replace("SELECT *", "SELECT 1", 1)
            return int(conn.exec_driver_sql(f"SELECT COUNT(*) FROM ({inner}) _c").scalar() or 0)  # type: ignore[arg-type]
        except Exception:
            return None
