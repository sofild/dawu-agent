"""DuckDB adapter: read-only file databases via ``duckdb-engine``."""

from __future__ import annotations

from typing import Any

from dawu_agent.data.dialects.generic import GenericAdapter


class DuckDBAdapter(GenericAdapter):
    name = "duckdb"

    def read_only_connect_args(self, url: Any) -> dict[str, Any]:
        # In-memory databases cannot be opened read-only; file databases can.
        database = getattr(url, "database", None) if url is not None else None
        if database and str(database) != ":memory:":
            return {"read_only": True}
        return {}
