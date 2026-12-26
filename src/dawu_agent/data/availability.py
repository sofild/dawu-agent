"""Availability check (链路 B step P3): can the archived data answer this intent?

Every check records *why* it passed or failed, so an unsatisfiable question
yields an honest explanation plus the missing piece (registered as a DataGap)
instead of a wrong number.

Statuses (highest severity wins):

- ``direct``        every metric / dimension / filter is defined and reachable.
- ``derivable``     answerable, but something must be computed or a 口径 agreed —
                    typically a measure column exists while no metric defines it.
- ``blocked``       answerable once the user acts (confirm a candidate
                    relationship, survey the source). Nothing executes meanwhile.
- ``unsatisfiable`` a required field or metric does not exist in the data.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from dawu_agent.data.intent import AnalysisIntent, SourceContext, expression_table

STATUS_ORDER = ("direct", "derivable", "blocked", "unsatisfiable")


@dataclass
class AvailabilityReport:
    """Outcome of the seven availability checks for one intent."""

    status: str = "direct"
    checks: list[dict[str, Any]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    derived_metrics: list[dict[str, str]] = field(default_factory=list)
    time_column: str = ""
    required_tables: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check(report: AvailabilityReport, name: str, passed: bool, detail: str) -> None:
    report.checks.append({"check": name, "passed": passed, "detail": detail})


def _worsen(report: AvailabilityReport, status: str) -> None:
    if STATUS_ORDER.index(status) > STATUS_ORDER.index(report.status):
        report.status = status


def check_availability(
    intent: AnalysisIntent,
    ctx: SourceContext,
    semantic: Any | None = None,
) -> AvailabilityReport:
    """Run the availability checks for ``intent`` against the archived source."""
    report = AvailabilityReport()
    required_tables: list[str] = []

    # 1. The source must be archived: nothing can be verified against a live
    #    schema, so an unsurveyed source is blocked rather than guessed at.
    _check(report, "source_surveyed", ctx.surveyed, f"{len(ctx.tables)} tables archived")
    if not ctx.surveyed:
        report.actions.append(f"先运行 survey_datasource 调研数据源 '{intent.source}'")
        _worsen(report, "blocked")
        report.reasons.append("数据源尚未调研，无法核对字段与关系")
        report.required_tables = required_tables
        return report

    # 2. Every metric is either defined in the semantic layer or derived from a
    #    column that exists; a derived measure needs the user to confirm the 口径.
    for metric in intent.metrics:
        if metric.name:
            _check(report, f"metric:{metric.name}", True, "defined in the semantic layer")
            continue
        column_refs = re.findall(r"\b([A-Za-z_]\w*\.[A-Za-z_]\w*)\b", metric.expression)
        if "COUNT(*)" in metric.expression.upper().replace(" ", "") or (
            column_refs and all(ctx.column(ref) is not None for ref in column_refs)
        ):
            report.derived_metrics.append(
                {"term": metric.term, "expression": metric.expression, "status": "proposed"}
            )
            report.reasons.append(
                f"指标 '{metric.term}' 未在语义层定义，将按 {metric.expression} 计算；请确认口径"
            )
            report.actions.append(f"与用户确认 '{metric.term}' 的口径后，可固化为指标定义")
            _worsen(report, "derivable")
            continue
        _check(report, f"metric:{metric.term}", False, f"expression {metric.expression!r} invalid")
        report.missing.append(f"指标 '{metric.term}' 的度量字段")
        _worsen(report, "unsatisfiable")
    if not intent.metrics and intent.intent != "lookup":
        _check(report, "metric", False, "no measure could be located for an aggregate question")
        report.missing.append("度量字段/指标")
        _worsen(report, "unsatisfiable")

    # 3. Field existence: dimensions, filters and the time column must be archived.
    for ref in [*intent.dimensions, *(f.column for f in intent.filters if f.column)]:
        column = ctx.column(ref)
        if column is None:
            _check(report, f"field:{ref}", False, "not in the catalog")
            report.missing.append(f"字段 '{ref}'")
            _worsen(report, "unsatisfiable")
        else:
            _check(report, f"field:{ref}", True, column.comment or column.type)
            if ref not in required_tables:
                required_tables.append(column.table)
    time_column = ctx.column(intent.time_range.column) if intent.time_range.column else None
    if intent.time_range.start and time_column is None:
        report.missing.append("时间字段")
        report.reasons.append("问题限定了时间范围，但数据源没有可用的时间字段")
        _worsen(report, "unsatisfiable")
    elif time_column is not None:
        report.time_column = time_column.ref
        required_tables.append(time_column.table)

    # 3b. Grouping concepts the parser could not place ("各渠道" with no channel
    #     column) or columns the model invented: the question cannot be answered.
    unknown = [
        a for a in intent.ambiguities if a.startswith(("未找到字段", "模型引用了不存在"))
    ]
    if unknown:
        _check(report, "field_concepts", False, "; ".join(unknown))
        report.missing.extend(unknown)
        _worsen(report, "unsatisfiable")

    # 4. Time coverage: a range outside the archived min/max yields no rows.
    if time_column is not None and intent.time_range.start:
        low, high = time_column.profile.get("min_value"), time_column.profile.get("max_value")
        if low is not None and high is not None:
            outside = str(intent.time_range.end) <= str(low) or str(intent.time_range.start) >= str(high)  # noqa: E501
            _check(
                report,
                "time_coverage",
                not outside,
                f"request [{intent.time_range.start}, {intent.time_range.end}) "
                f"vs data [{low}, {high}]",
            )
            if outside:
                report.warnings.append(
                    f"时间范围 [{intent.time_range.start}, {intent.time_range.end}) 超出数据覆盖 "
                    f"[{low}, {high}]，结果大概率为空"
                )

    # 5. Quality: columns that are mostly NULL make the answer unreliable.
    for ref in [*(c for c in intent.dimensions), *(f.column for f in intent.filters if f.column)]:
        column = ctx.column(ref)
        null_rate = (column.profile.get("null_rate") if column else None) or 0
        if null_rate > 0.5:
            report.warnings.append(f"字段 '{ref}' 空值率 {null_rate:.0%}，结果可能不完整")
    _check(report, "quality", not report.warnings, "null-rate scan of involved columns")

    # 6. Join reachability: required tables must connect through confirmed links.
    base = intent.base_table
    tables = {t for t in [base, *(expression_table(m.expression) for m in intent.metrics)] if t}
    tables.update(required_tables)
    tables.update(ref.split(".", 1)[0] for ref in intent.dimensions)
    report.required_tables = sorted(tables)
    unreachable: list[str] = []
    if base and base in ctx.tables:
        for table in report.required_tables:
            if table == base:
                continue
            if ctx.join_path(base, table) is None:
                unreachable.append(table)
    _check(
        report,
        "join_reachability",
        not unreachable,
        "confirmed relationships connect " + ", ".join(report.required_tables)
        if not unreachable
        else f"no confirmed path from '{base}' to {unreachable}",
    )
    for table in unreachable:
        candidates = [
            rel
            for rel in ctx.candidates
            if {rel["src_table"], rel["dst_table"]} == {base, table}
        ]
        if candidates:
            rel = candidates[0]
            report.actions.append(
                f"确认候选关系 #{rel['id']}: {rel['src_table']} -> {rel['dst_table']}"
                f"（dawu catalog confirm {rel['id']}）后即可自动 JOIN"
            )
            report.reasons.append(f"表 '{table}' 只能通过未确认的关系到达，暂不自动 JOIN")
            _worsen(report, "blocked")
        else:
            report.missing.append(f"表 '{base}' 与 '{table}' 之间的关系")
            _worsen(report, "unsatisfiable")

    # 7. Sample sufficiency: an empty base table answers nothing.
    base_info = ctx.tables.get(base) if base else None
    rows = base_info.row_estimate if base_info else None
    _check(report, "sample_size", rows is None or rows > 0, f"row_estimate={rows}")
    if rows == 0:
        report.missing.append(f"表 '{base}' 没有数据")
        _worsen(report, "unsatisfiable")
    elif rows is not None and rows < 20:
        report.warnings.append(f"表 '{base}' 仅约 {rows} 行，统计结论可能不稳定")

    if intent.ambiguities:
        report.warnings.extend(intent.ambiguities)
    if report.status == "unsatisfiable" and not report.reasons:
        report.reasons.append("缺少: " + "; ".join(report.missing))
    return report
