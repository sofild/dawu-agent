"""Dialect registry: SQLAlchemy dialect name → adapter class.

Add a new engine by writing an adapter module and adding one entry here.
Unknown dialects fall back to :class:`GenericAdapter`, which relies on the
SQLAlchemy inspector and therefore works for most engines out of the box.
"""

from __future__ import annotations

from dawu_agent.data.dialects.base import (
    ColumnMeta,
    DialectAdapter,
    TableMeta,
)
from dawu_agent.data.dialects.clickhouse import ClickHouseAdapter
from dawu_agent.data.dialects.duckdb import DuckDBAdapter
from dawu_agent.data.dialects.generic import GenericAdapter
from dawu_agent.data.dialects.mssql import MSSQLAdapter
from dawu_agent.data.dialects.mysql import MySQLAdapter
from dawu_agent.data.dialects.oracle import OracleAdapter
from dawu_agent.data.dialects.postgres import PostgresAdapter
from dawu_agent.data.dialects.sqlite import SQLiteAdapter

DIALECT_REGISTRY: dict[str, type[DialectAdapter]] = {
    "sqlite": SQLiteAdapter,
    "duckdb": DuckDBAdapter,
    "mysql": MySQLAdapter,
    "mariadb": MySQLAdapter,
    "postgresql": PostgresAdapter,
    "clickhouse": ClickHouseAdapter,
    "oracle": OracleAdapter,
    "mssql": MSSQLAdapter,
}

_ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "pg": "postgresql",
    "sqlserver": "mssql",
    "oracle+oracledb": "oracle",
    "clickhouse+native": "clickhouse",
    "clickhouse+http": "clickhouse",
    "mssql+pyodbc": "mssql",
}


def get_adapter(dialect_name: str) -> DialectAdapter:
    """Return an adapter instance for a dialect name (never raises)."""
    name = (dialect_name or "").lower()
    name = _ALIASES.get(name, name)
    return DIALECT_REGISTRY.get(name, GenericAdapter)()


__all__ = [
    "ColumnMeta",
    "DIALECT_REGISTRY",
    "DialectAdapter",
    "TableMeta",
    "get_adapter",
]
