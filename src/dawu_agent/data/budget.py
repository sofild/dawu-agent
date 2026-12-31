"""Data cost budget (P4): per-session caps on queries, rows and database time.

The agent-level :mod:`dawu_agent.core.budget` limits tokens and turns; this one
limits what the data subsystem may pull out of the databases. Every execution
reserves one query and, when it returns, books its rows and elapsed time. Once a
cap is reached the executor refuses further queries with a reason instead of
silently degrading — the user decides whether to raise the budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock


@dataclass
class DataBudget:
    """``0`` on a dimension means unlimited."""

    max_queries: int = 200
    max_rows: int = 100_000
    max_ms: int = 600_000
    queries: int = 0
    rows: int = 0
    elapsed_ms: int = 0
    # 并行只读工具会在多个线程里同时 reserve/consume，计数必须加锁，
    # 否则预算上限会被并发穿透。
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    def reserve(self) -> str | None:
        """Book one query; returns the refusal reason when a cap is already hit."""
        with self._lock:
            if self.max_queries and self.queries >= self.max_queries:
                return f"data budget exhausted: {self.queries} queries (max {self.max_queries})"
            if self.max_rows and self.rows >= self.max_rows:
                return f"data budget exhausted: {self.rows} rows (max {self.max_rows})"
            if self.max_ms and self.elapsed_ms >= self.max_ms:
                return f"data budget exhausted: {self.elapsed_ms} ms (max {self.max_ms})"
            self.queries += 1
            return None

    def consume(self, row_count: int, elapsed_ms: int) -> None:
        with self._lock:
            self.rows += max(0, int(row_count))
            self.elapsed_ms += max(0, int(elapsed_ms))

    def reset(self) -> None:
        with self._lock:
            self.queries = self.rows = self.elapsed_ms = 0

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "queries": self.queries,
                "max_queries": self.max_queries,
                "rows": self.rows,
                "max_rows": self.max_rows,
                "elapsed_ms": self.elapsed_ms,
                "max_ms": self.max_ms,
            }
