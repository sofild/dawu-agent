"""Cross-source fusion (P5): pull each side from its own database, join in DuckDB.

A question that spans two databases cannot be answered with one SQL statement.
The fusion runs two guarded queries (one per source, each with its own budget
and PII masking), loads both result sets into an in-memory DuckDB and joins
them on the registered key pair. Right-side columns are prefixed ``r_`` so a
same-named column on both sides never collides.

When no key pair is known the caller must say so instead of guessing: the
catalog's ``cross_source_links`` are the only place that records one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import duckdb
import pandas as pd

from dawu_agent.data.executor import QueryResult, ReadOnlyExecutor


@dataclass
class FusionSide:
    """One source's contribution: a read-only query and its join key."""

    source: str
    sql: str
    key: str  # output column name that joins to the other side


@dataclass
class FusionResult:
    ok: bool = False
    rows: list[dict[str, Any]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    row_count: int = 0
    left_rows: int = 0
    right_rows: int = 0
    run_ids: list[int] = field(default_factory=list)
    masked_columns: list[str] = field(default_factory=list)
    error: str = ""
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "rows": self.rows,
            "columns": self.columns,
            "row_count": self.row_count,
            "left_rows": self.left_rows,
            "right_rows": self.right_rows,
            "run_ids": self.run_ids,
            "masked_columns": self.masked_columns,
            "error": self.error,
            "truncated": self.truncated,
        }


JOINS = {"inner": "INNER JOIN", "left": "LEFT JOIN", "right": "RIGHT JOIN", "full": "FULL JOIN"}


class CrossSourceFusion:
    def __init__(self, executor: ReadOnlyExecutor) -> None:
        self.executor = executor

    async def fuse(
        self,
        left: FusionSide,
        right: FusionSide,
        how: str = "inner",
        max_rows: int = 500,
    ) -> FusionResult:
        """Execute both sides and join them; ``how`` ∈ inner | left | right | full."""
        result = FusionResult()
        join = JOINS.get(how.lower())
        if join is None:
            result.error = f"unsupported join type '{how}' (use {', '.join(JOINS)})"
            return result
        outcomes: list[QueryResult] = []
        for side in (left, right):
            outcome = await self.executor.execute_async(
                side.source, side.sql, max_rows=max(max_rows * 10, max_rows)
            )
            outcomes.append(outcome)
            if not outcome.ok:
                result.error = f"{side.source}: {outcome.error}"
                return result
            if side.key not in outcome.columns:
                result.error = (
                    f"{side.source}: key column '{side.key}' missing from result "
                    f"(columns: {', '.join(outcome.columns)})"
                )
                return result
            if outcome.run_id is not None:
                result.run_ids.append(outcome.run_id)
            result.masked_columns.extend(f"{side.source}.{c}" for c in outcome.masked_columns)
        left_out, right_out = outcomes
        result.left_rows, result.right_rows = left_out.row_count, right_out.row_count

        frame_left = pd.DataFrame(left_out.rows, columns=left_out.columns)
        frame_right = pd.DataFrame(right_out.rows, columns=right_out.columns)
        # Right-side columns get an ``r_`` prefix so same-named columns never collide.
        frame_right = frame_right.rename(
            columns={c: c if c == right.key else f"r_{c}" for c in frame_right.columns}
        )
        select = ", ".join(
            [*(f'l."{c}"' for c in frame_left.columns)]
            + [*(f'r."{c}"' for c in frame_right.columns if c != right.key)]
        )
        sql = (
            f"SELECT {select} FROM left_frame l {join} right_frame r "
            f'ON l."{left.key}" = r."{right.key}" LIMIT {int(max_rows) + 1}'
        )
        connection = duckdb.connect(":memory:")
        try:
            connection.register("left_frame", frame_left)
            connection.register("right_frame", frame_right)
            fused = connection.execute(sql).fetchdf()
        finally:
            connection.close()
        result.truncated = len(fused) > max_rows
        fused = fused.head(max_rows)
        result.columns = [str(c) for c in fused.columns]
        result.rows = _plain(fused)
        result.row_count = len(result.rows)
        result.ok = True
        return result


def _plain(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Records with NaN → None and numpy scalars → Python scalars."""
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for key, value in record.items():
            if value is None or (isinstance(value, float) and pd.isna(value)):
                clean[key] = None
                continue
            try:
                clean[key] = value.item() if hasattr(value, "item") else value
            except (ValueError, AttributeError):
                clean[key] = value
        rows.append(clean)
    return rows
