"""Data profiling: per-column statistics computed from bounded samples.

Every statistic here is computed on a sample (``LIMIT sample_rows``), never a
full scan, so profiling a billion-row table costs the same as profiling a
small one. Results feed the catalog (``column_assets.profile_json``) and give
the planner the grain/quality signals the blueprint calls "profiles".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd
from sqlalchemy.engine import Connection

from dawu_agent.data.dialects.base import DialectAdapter, TableMeta

SAMPLE_EXAMPLES = 3
TOP_VALUES = 5


@dataclass
class ColumnProfile:
    """Sample-based statistics for one column."""

    data_kind: str = "unknown"  # numeric | string | datetime | boolean | json | unknown
    null_rate: float | None = None
    distinct_count: int | None = None
    distinct_ratio: float | None = None
    min_value: Any = None
    max_value: Any = None
    top_values: list[dict[str, Any]] = field(default_factory=list)
    is_unique: bool | None = None
    examples: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def profile_table(
    conn: Connection,
    adapter: DialectAdapter,
    table: TableMeta,
    sample_rows: int = 5000,
) -> dict[str, ColumnProfile]:
    """Profile every column of ``table`` from one bounded sample."""
    sql = adapter.sample_rows_sql(table.schema, table.name, sample_rows)
    try:
        frame = pd.read_sql_query(sql, conn)
    except Exception:
        return {}
    profiles: dict[str, ColumnProfile] = {}
    for name in frame.columns:
        try:
            profiles[str(name)] = _profile_series(frame[name])
        except Exception:
            profiles[str(name)] = ColumnProfile()
    return profiles


def profile_column(
    conn: Connection,
    adapter: DialectAdapter,
    schema: str,
    table: str,
    column: str,
    sample_rows: int = 5000,
) -> ColumnProfile:
    """Profile one column live (not persisted); the survey stores table profiles."""
    qualified = adapter.qualified_name(schema, table)
    sql = (
        f"SELECT {adapter.quote_ident(column)} AS v FROM {qualified} "
        f"LIMIT {int(sample_rows)}"
    )
    frame = pd.read_sql_query(sql, conn)
    return _profile_series(frame["v"]) if "v" in frame.columns else ColumnProfile()


def _profile_series(series: pd.Series) -> ColumnProfile:
    profile = ColumnProfile()
    total = int(len(series))
    if total == 0:
        return profile

    non_null = series.dropna()
    profile.null_rate = round(1 - len(non_null) / total, 4)
    if non_null.empty:
        return profile

    profile.data_kind = _data_kind(non_null)
    distinct = int(non_null.nunique(dropna=True))
    profile.distinct_count = distinct
    profile.distinct_ratio = round(distinct / total, 4)
    profile.is_unique = distinct == len(non_null)
    profile.examples = [_plain(v) for v in non_null.head(SAMPLE_EXAMPLES).tolist()]

    if profile.data_kind == "numeric":
        numeric = pd.to_numeric(non_null, errors="coerce").dropna()
        if not numeric.empty:
            profile.min_value = _plain(numeric.min())
            profile.max_value = _plain(numeric.max())
    elif profile.data_kind in {"string", "datetime"}:
        ordered = non_null.astype(str).sort_values()
        profile.min_value = _plain(ordered.iloc[0])
        profile.max_value = _plain(ordered.iloc[-1])

    if profile.data_kind in {"string", "boolean", "json"} or distinct <= 50:
        counts = non_null.value_counts(dropna=True).head(TOP_VALUES)
        profile.top_values = [
            {"value": _plain(value), "count": int(count)} for value, count in counts.items()
        ]
    return profile


def _data_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    sample = series.astype(str).head(20).str.strip()
    if sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.8:
        return "datetime"
    if sample.str.match(r"^[\[{]").mean() > 0.5:
        return "json"
    return "string"


def _plain(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain Python for JSON storage."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        return value.item()  # numpy scalar
    except (AttributeError, ValueError):
        return str(value)
