"""Read-only SQL execution with row caps, spill-to-disk and a query ledger.

Every execution goes through :class:`dawu_agent.data.sqlguard.SQLGuard` first;
the executor itself adds the runtime protections the guard cannot give:
row-count truncation, elapsed-time measurement, spilling oversized results to
CSV files (the LLM only sees a summary + file link) and a QueryRun ledger entry
in the catalog.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from sqlalchemy import text

from dawu_agent.data.access import TablePolicy
from dawu_agent.data.budget import DataBudget
from dawu_agent.data.connections import ConnectionManager, dialect_of
from dawu_agent.data.dialects import get_adapter
from dawu_agent.data.privacy import mask_rows
from dawu_agent.data.sqlguard import SQLGuard, TableResolver

if TYPE_CHECKING:
    from dawu_agent.data.catalog import DataCatalog


@dataclass
class QueryResult:
    """One execution outcome; rows are always JSON-safe primitives."""

    source: str
    sql: str
    ok: bool = False
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    elapsed_ms: int = 0
    error: str = ""
    warnings: list[str] = field(default_factory=list)
    spilled_path: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    run_id: int | None = None
    masked_columns: list[str] = field(default_factory=list)  # PII governance
    status: str = ""  # ok | rejected | error (ledger status)


class ReadOnlyExecutor:
    """Executes guard-approved SQL and records every run in the catalog ledger."""

    def __init__(
        self,
        manager: ConnectionManager,
        catalog: DataCatalog | None = None,
        default_limit: int = 500,
        inline_max_rows: int = 200,
        results_dir: str | Path = "workspace/results",
        mask_pii: bool = True,
        budget: DataBudget | None = None,
        table_policy: TablePolicy | None = None,
    ) -> None:
        self.manager = manager
        self.catalog = catalog
        self.default_limit = int(default_limit)
        self.inline_max_rows = int(inline_max_rows)
        self.results_dir = Path(results_dir)
        self.mask_pii = bool(mask_pii)
        self.budget = budget if budget is not None else DataBudget()
        self.table_policy = table_policy

    async def execute_async(
        self, source: str, sql: str, max_rows: int | None = None
    ) -> QueryResult:
        """Run :meth:`execute` in a worker thread (DB drivers are blocking)."""
        return await asyncio.to_thread(self.execute, source, sql, max_rows)

    def execute(self, source: str, sql: str, max_rows: int | None = None) -> QueryResult:
        result = QueryResult(source=source, sql=sql)
        try:
            source_config = self.manager.get_source(source)
            dialect = dialect_of(source_config.url)
        except Exception as e:  # noqa: BLE001 - unknown source is a user-facing error
            result.error = str(e)
            return self._finish(result, status="error")

        limit = min(
            int(max_rows or source_config.max_rows or self.default_limit), self.default_limit
        )
        # Fetch one extra row to detect truncation: the guard bakes LIMIT into
        # the SQL, so `fetchmany(limit)` alone could not tell "exactly limit
        # rows" from "more rows available".
        guard = SQLGuard(default_limit=limit + 1, table_resolver=self._resolver_for(source))
        verdict = guard.validate(sql, dialect=dialect)
        if not verdict.ok:
            result.error = self._annotate_error(source, "; ".join(verdict.errors))
            return self._finish(result, status="rejected")
        denied = self._denied_table(source, verdict.tables)
        if denied:
            result.error = f"table '{denied}' is denied by a data-scope permission rule"
            return self._finish(result, status="rejected")
        exhausted = self.budget.reserve()
        if exhausted:
            result.error = exhausted
            return self._finish(result, status="rejected")

        started = time.perf_counter()
        try:
            engine = self.manager.get_engine(source)
            with engine.connect() as conn:
                outcome = conn.execute(text(verdict.sql))
                keys = [str(k) for k in outcome.keys()]  # noqa: SIM118 - RMKeyView needs keys()
                fetched = outcome.fetchmany(limit + 1)
        except Exception as re:  # noqa: BLE001 - DB errors are user-facing
            result.error = f"{type(re).__name__}: {re}"
            result.elapsed_ms = int((time.perf_counter() - started) * 1000)
            self.budget.consume(0, result.elapsed_ms)
            return self._finish(result, status="error")

        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        self.budget.consume(min(len(fetched), limit), result.elapsed_ms)
        result.truncated = len(fetched) > limit
        if result.truncated:
            fetched = fetched[:limit]
        result.columns = keys
        result.rows = [_jsonable(dict(zip(keys, row, strict=False))) for row in fetched]
        if self.mask_pii and result.rows:
            pii = self._pii_columns(source, [table for _schema, table in verdict.tables])
            result.rows, result.masked_columns = mask_rows(result.rows, pii)
        result.row_count = len(result.rows)
        result.warnings = verdict.warnings
        result.summary = _numeric_summary(result.columns, result.rows)
        result.ok = True

        if result.row_count > self.inline_max_rows:
            result.spilled_path = self._spill(source, result.columns, result.rows)
        return self._finish(result, status="ok")

    # ── Helpers ────────────────────────────────────────────────────────

    def _annotate_error(self, source: str, error: str) -> str:
        """Append closest archived table names to a "table not found" error (P1-4).

        Lets the model self-correct a mistyped/guessed table name in one retry
        instead of scanning the schema with SQL.
        """
        if self.catalog is None or "not found" not in error:
            return error
        import re

        hints: list[str] = []
        for match in re.finditer(r"table '([^']+)' not found", error):
            raw = match.group(1)
            name = raw.split(".")[-1]
            schemas = [raw.split(".")[0]] if "." in raw else [""]
            for schema in schemas:
                candidates = self._suggest_tables(source, name, schema)
                if candidates:
                    hints.append(f"'{raw}' → 可能想写: {', '.join(candidates)}")
                    break
        if not hints:
            return error
        return error + " | " + "; ".join(hints)

    def _suggest_tables(self, source: str, name: str, schema: str = "") -> list[str]:
        if self.catalog is None:
            return []
        try:
            candidates = self.catalog.suggest_tables(source, name, limit=5)
            if not schema or not candidates:
                return candidates
            by_name = {
                str(t["table_name"]): (t["schema_name"] or "")
                for t in self.catalog.list_tables(source)
            }
            filtered = [c for c in candidates if by_name.get(c, "").lower() == schema.lower()]
            return filtered or candidates
        except Exception:  # noqa: BLE001 - suggestions are best-effort
            return []

    def _denied_table(self, source: str, tables: list[tuple[str, str]]) -> str | None:
        if self.table_policy is None:
            return None
        denied = [
            f"{source}.{table}"
            for _schema, table in tables
            if self.table_policy.denies(source, table)
        ]
        return denied[0] if denied else None

    def _pii_columns(self, source: str, tables: list[str]) -> set[str]:
        if self.catalog is None or not tables:
            return set()
        try:
            return self.catalog.pii_column_names(source, tables)
        except Exception:  # noqa: BLE001 - masking must never break a query
            return set()

    def _resolver_for(self, source: str) -> TableResolver | None:
        """Column resolver bound to one source; None skips checks for unsurveyed sources."""
        if self.catalog is None or not self.catalog.list_tables(source):
            return None
        adapter = get_adapter(dialect_of(self.manager.get_source(source).url))

        def resolve(schema: str, table: str) -> set[str] | None:
            # System objects (sqlite_master, information_schema.*) are legal
            # SELECT targets the catalog never archives: skip, don't reject.
            if adapter.is_introspection_object(schema, table):
                return set()
            columns = None
            if self.catalog is not None:
                columns = self.catalog.get_table_columns(source, schema or "", table)
                if columns is None and not schema:
                    # Unqualified name in a MySQL source: tables are archived
                    # under their database name, so fall back to any schema.
                    columns = self.catalog.get_table_columns_any_schema(source, table)
            if columns is None:
                return None
            return {str(c["name"]) for c in columns}

        return resolve

    def _spill(self, source: str, columns: list[str], rows: list[dict[str, Any]]) -> str:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        digest = hashlib.sha1(f"{source}{stamp}".encode(), usedforsecurity=False).hexdigest()[:8]
        path = self.results_dir / f"{source}_{stamp}_{digest}.csv"
        pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")
        return str(path)

    def _finish(self, result: QueryResult, status: str) -> QueryResult:
        result.status = status
        if self.catalog is not None:
            result.run_id = self.catalog.record_query_run(
                source=result.source,
                sql=result.sql,
                status=status,
                rows=result.row_count,
                latency_ms=result.elapsed_ms,
                error=result.error,
                summary=result.summary,
            )
        return result


def _jsonable(value: Any) -> Any:
    """Convert DB values to JSON-safe primitives (dates, decimals, bytes)."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _numeric_summary(columns: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Min/mean/max for numeric columns; null counts for everything else."""
    summary: dict[str, Any] = {}
    for column in columns:
        values = [row.get(column) for row in rows]
        non_null = [v for v in values if v is not None]
        if not non_null:
            continue
        numeric = [v for v in non_null if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if numeric:
            summary[column] = {
                "count": len(numeric),
                "min": min(numeric),
                "max": max(numeric),
                "mean": sum(numeric) / len(numeric),
            }
        else:
            summary[column] = {"count": len(non_null), "distinct": len(set(map(str, non_null)))}
    return summary
