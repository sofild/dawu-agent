"""Delivery (链路 B step P6): turn an AnalysisResult into what the user asked for.

Every deliverable — table, summary, CSV/JSON/Excel file, chart spec, report
outline — carries the same footnote: the 口径 (metric definition and filters),
the exact SQL, the source tables and the survey snapshot time, so a number is
never presented without its lineage.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dawu_agent.data.analyst import AnalysisResult
from dawu_agent.data.planner import is_metric_alias

INLINE_ROWS = 30
# Deliberately permissive: 100-column CSVs are unreadable inline, not wrong.
INLINE_COLS = 8


@dataclass
class Delivery:
    """One rendered deliverable plus the files it wrote."""

    format: str
    text: str  # what the model reads back (summary + table + footnote)
    rows: list[dict[str, Any]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    chart: dict[str, Any] | None = None
    footnote: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = {"format": self.format, "text": self.text, "footnote": self.footnote}
        if self.rows:
            data["rows"] = self.rows[:INLINE_ROWS]
            data["row_count"] = len(self.rows)
        if self.columns:
            data["columns"] = self.columns
        if self.files:
            data["files"] = self.files
        if self.chart:
            data["chart"] = self.chart
        return data


# ── Footnote (口径 + SQL + lineage) ────────────────────────────────────────


def build_footnote(result: AnalysisResult, snapshot_at: str = "") -> str:
    """The 三件套 every deliverable carries: 口径, SQL, source tables + snapshot."""
    lines: list[str] = []
    conventions = [c for c in result.notes if c.startswith("口径")]
    if conventions:
        lines.append("口径: " + "; ".join(c.removeprefix("口径: ") for c in conventions))
    if result.sql:
        lines.append("SQL: " + " ".join(result.sql.split()))
    if result.tables:
        source = f" (数据源 {result.source}" + (f", 快照 {snapshot_at}" if snapshot_at else "")
        lines.append(f"来源表: {', '.join(result.tables)}{source})")
    if result.knowledge:
        lines.append("知识库依据: " + "; ".join(k["ref"] for k in result.knowledge[:3]))
    return "\n".join(lines)


# ── Renderers ──────────────────────────────────────────────────────────────


def render_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Compact pipe table; wide cells are trimmed so the model sees the shape, not noise."""
    if not rows:
        return "(no rows)"
    columns = columns or list(rows[0].keys())
    shown = columns[:INLINE_COLS]
    if len(columns) > INLINE_COLS:
        shown.append("…")

    def cell(value: Any) -> str:
        text = "" if value is None else str(value)
        return text if len(text) <= 40 else text[:37] + "..."

    header = " | ".join(shown)
    lines = [header, "-" * len(header)]
    real = [c for c in shown if c != "…"]
    overflow = ["…"] if len(real) < len(shown) else []
    for row in rows[:INLINE_ROWS]:
        lines.append(" | ".join([*(cell(row.get(c)) for c in real), *overflow]))
    if len(rows) > INLINE_ROWS:
        lines.append(f"... ({len(rows) - INLINE_ROWS} more rows)")
    return "\n".join(lines)


def summarize(result: AnalysisResult) -> str:
    """One or two sentences stating the answer when the shape allows it."""
    rows = result.rows or []
    if not rows:
        return "查询结果为空。"
    metric_columns = [c for c in rows[0] if is_metric_alias(c)]
    if len(rows) == 1:
        parts = [f"{c} = {rows[0][c]}" for c in rows[0] if rows[0][c] is not None]
        return "；".join(parts) + "。"
    if metric_columns:
        metric = metric_columns[0]
        dims = [c for c in rows[0] if c not in metric_columns]
        total = sum(r[metric] for r in rows if isinstance(r[metric], (int, float)))
        top = max(rows, key=lambda r: r[metric] if isinstance(r[metric], (int, float)) else 0)
        label = " / ".join(str(top[d]) for d in dims) or "最大项"
        return (
            f"共 {len(rows)} 组，{metric} 合计 {total}；最高为 {label}（{top[metric]}）。"
        )
    return f"共 {len(rows)} 行。"


# ── File writers ───────────────────────────────────────────────────────────


def _write_csv(rows: list[dict[str, Any]], columns: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(rows: list[dict[str, Any]], path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"rows": rows, "row_count": len(rows), **meta}
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    path.write_text(text, encoding="utf-8")


def _write_excel(rows: list[dict[str, Any]], columns: list[str], path: Path) -> bool:
    try:
        import pandas as pd
    except ImportError:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_excel(path, index=False)
    return True


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ── Entry point ────────────────────────────────────────────────────────────


def deliver(
    result: AnalysisResult,
    output_format: str = "",
    results_dir: str | Path = "workspace/results",
    snapshot_at: str = "",
) -> Delivery:
    """Render ``result`` in ``output_format`` (defaults to the intent's request)."""
    fmt = (output_format or result.intent.get("output_format") or "table").lower()
    footnote = build_footnote(result, snapshot_at)
    rows = result.rows or []
    columns = list(rows[0].keys()) if rows else []
    delivery = Delivery(format=fmt, text="", rows=rows, columns=columns, footnote=footnote)
    if result.status != "answered":
        delivery.text = result.explain()
        return delivery

    table = render_table(rows, columns)
    summary = summarize(result)
    base = f"{summary}\n\n{table}" if fmt != "summary" else summary
    directory = Path(results_dir)
    stem = _stamp()
    remarks: list[str] = []

    if fmt in ("csv", "json", "excel", "chart", "report"):
        # Every file-bearing format also gets the data file chart/report tools consume.
        csv_path = directory / f"query_{stem}.csv"
        _write_csv(rows, columns, csv_path)
        delivery.files.append(str(csv_path))
    if fmt == "json":
        json_path = directory / f"query_{stem}.json"
        _write_json(rows, json_path, {"footnote": footnote, "sql": result.sql})
        delivery.files.append(str(json_path))
    elif fmt == "excel":
        xlsx_path = directory / f"query_{stem}.xlsx"
        if _write_excel(rows, columns, xlsx_path):
            delivery.files.append(str(xlsx_path))
        else:
            remarks.append("Excel 导出需要 pandas/openpyxl，已改为 CSV")
    if fmt == "chart" and len(columns) >= 2:
        y = next((c for c in columns if is_metric_alias(c)), columns[-1])
        x = next((c for c in columns if c != y), columns[0])
        delivery.chart = {
            "type": "bar" if not result.intent.get("time_range", {}).get("grain") else "line",
            "x": x,
            "y": y,
            "title": result.question,
            "data_file": delivery.files[0] if delivery.files else "",
        }
    if fmt == "report":
        delivery.text = "\n".join(
            [
                f"# {result.question}",
                "",
                "## 结论",
                summary,
                "",
                "## 数据",
                table,
                "",
                "## 口径与数据来源",
                footnote,
            ]
        )
    else:
        delivery.text = base + ("\n\n" + footnote if footnote else "")
    if remarks:
        delivery.text += "\n\n(" + "; ".join(remarks) + ")"
    return delivery
