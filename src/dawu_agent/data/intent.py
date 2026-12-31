"""Analysis intent (链路 B step P1): a question becomes a structured AnalysisIntent.

Two parsers produce the same object:

1. **Rules** (:func:`parse_intent`) — always available and deterministic: time
   expressions, output format, ranking/trend keywords, limits, and terms that
   match the semantic layer (metrics) or the catalog (columns by name/comment,
   top values). Covers the common "metric × dimension × filter × time" shape.
2. **LLM** (:func:`parse_intent_with_llm`) — optional: the model fills the same
   JSON schema from a prompt listing available metrics and columns. Its output
   is validated with the same catalog checks, so a hallucinated column becomes
   an *ambiguity*, never a silently wrong query.

Anything a parser could not place lands in ``ambiguities``; the analyst
surfaces them to the user instead of guessing.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

from dawu_agent.data.semantic_store import SemanticStore

# ── Data model ──────────────────────────────────────────────────────────────


@dataclass
class TimeRange:
    """Half-open [start, end) ISO date range; ``grain`` is the requested grouping."""

    start: str | None = None
    end: str | None = None
    grain: str = ""  # day | week | month | quarter | year | ""
    column: str = ""  # table.column, resolved when known


@dataclass
class MetricRef:
    """One measure the question asks for."""

    term: str  # as the user wrote it
    name: str = ""  # semantic-layer metric name when resolved
    expression: str = ""  # SQL expression (semantic layer or derived)
    filters: list[str] = field(default_factory=list)  # 口径 filters that must apply
    grain: str = ""
    resolved: bool = False
    aggregate: str = ""  # SUM | COUNT | AVG | MIN | MAX when derived by rules


@dataclass
class FilterClause:
    """A WHERE condition; ``resolved`` means the column exists in the catalog."""

    term: str = ""
    column: str = ""  # table.column
    op: str = "="
    value: str = ""
    resolved: bool = False


@dataclass
class AnalysisIntent:
    """Structured reading of one data question."""

    question: str
    source: str = ""
    intent: str = "aggregate"  # lookup | aggregate | trend | ranking | distribution | compare
    metrics: list[MetricRef] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)  # table.column
    time_range: TimeRange = field(default_factory=TimeRange)
    filters: list[FilterClause] = field(default_factory=list)
    limit: int | None = None
    output_format: str = "table"  # table | summary | csv | json | excel | chart | report
    ambiguities: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    parse_method: str = "rules"  # rules | llm
    base_table: str = ""  # table the measure is computed on
    # 实体映射解析结果（P4-1）：如 {"school_code": ..., "upload_domain": ...,
    # "entity_name": "武汉大学"}
    entities: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # 内部守卫数据（``_`` 前缀，如 R1 用的 ``_universe`` 全集编码）只服务于
        # 规划期比对，绝不进任何序列化载荷（LLM brief / 工具结果），否则字典表
        # 全量编码会把上下文顶到几十 KB。
        entities = data.get("entities") or {}
        data["entities"] = {k: v for k, v in entities.items() if not str(k).startswith("_")}
        return data


# ── Catalog snapshot used for term resolution ───────────────────────────────


@dataclass
class ColumnRef:
    """One archived column with the bits intent resolution needs."""

    table: str
    schema: str
    name: str
    type: str
    comment: str
    role: str
    pii: bool
    profile: dict[str, Any] = field(default_factory=dict)

    @property
    def ref(self) -> str:
        return f"{self.table}.{self.name}"

    @property
    def is_numeric(self) -> bool:
        return self.profile.get("data_kind") == "numeric" or self.role == "measure"

    @property
    def top_values(self) -> list[str]:
        values = self.profile.get("top_values") or []
        return [str(v.get("value")) for v in values if v.get("value") is not None]


@dataclass
class TableInfo:
    schema: str
    name: str
    comment: str
    row_estimate: int | None
    columns: list[ColumnRef]

    @property
    def time_columns(self) -> list[ColumnRef]:
        return [c for c in self.columns if c.role == "time_dimension"]


class SourceContext:
    """Read-only snapshot of one source's archived tables, columns and relationships."""

    def __init__(
        self,
        source: str,
        tables: dict[str, TableInfo],
        relationships: list[dict[str, Any]],
        candidates: list[dict[str, Any]] | None = None,
        cross_source_links: list[dict[str, Any]] | None = None,
    ) -> None:
        self.source = source
        self.tables = tables
        # Confirmed links are the only ones the planner may JOIN on; candidates
        # are kept so availability can ask the user to confirm them.
        self.relationships = relationships
        self.candidates = candidates or []
        # Confirmed cross-source key pairs (either side of this source); only
        # these are surfaced to the model as ready-made cross-database joins.
        self.cross_source_links = cross_source_links or []

    @classmethod
    def load(cls, catalog: Any, source: str) -> SourceContext:
        """Build from the catalog, splitting relationships by confirmation state."""
        tables: dict[str, TableInfo] = {}
        for table in catalog.list_tables(source):
            columns = catalog.get_table_columns(source, table["schema_name"], table["table_name"])
            refs = []
            for column in columns or []:
                profile = column.get("profile_json")
                try:
                    profile = json.loads(profile) if isinstance(profile, str) else (profile or {})
                except ValueError:
                    profile = {}
                refs.append(
                    ColumnRef(
                        table=table["table_name"],
                        schema=table["schema_name"] or "",
                        name=column["name"],
                        type=column.get("type", ""),
                        comment=column.get("comment") or "",
                        role=column.get("semantic_role") or "",
                        pii=bool(column.get("pii")),
                        profile=profile,
                    )
                )
            tables[table["table_name"]] = TableInfo(
                schema=table["schema_name"] or "",
                name=table["table_name"],
                comment=table.get("comment") or "",
                row_estimate=table.get("row_estimate"),
                columns=refs,
            )
        relationships = catalog.list_relationships(source_name=source)
        links: list[dict[str, Any]] = []
        lister = getattr(catalog, "list_cross_source_links", None)
        if callable(lister):
            links = lister(source, status="confirmed")
        return cls(
            source,
            tables,
            [r for r in relationships if r["status"] == "confirmed"],
            [r for r in relationships if r["status"] == "candidate"],
            links,
        )

    @property
    def surveyed(self) -> bool:
        return bool(self.tables)

    def columns(self) -> list[ColumnRef]:
        return [c for table in self.tables.values() for c in table.columns]

    def column(self, ref: str) -> ColumnRef | None:
        """Look up ``table.column``; a bare name resolves when unique across the source."""
        if "." in ref:
            table, _, name = ref.partition(".")
            info = self.tables.get(table)
            return next((c for c in info.columns if c.name == name), None) if info else None
        hits = [c for c in self.columns() if c.name == ref]
        return hits[0] if len(hits) == 1 else None

    def find_columns(self, term: str) -> list[ColumnRef]:
        """Columns whose name or comment equals/contains ``term``; best matches first."""
        needle = term.strip().lower()
        if not needle:
            return []
        hits: list[ColumnRef] = []
        for column in self.columns():
            names = [column.name.lower()]
            if column.comment:
                names.append(column.comment.lower())
            if any(name == needle or (len(needle) >= 2 and needle in name) for name in names):
                hits.append(column)
        hits.sort(key=lambda c: (c.name.lower() != needle, not bool(c.comment), len(c.comment)))
        return hits

    def join_path(self, start: str, target: str) -> list[dict[str, Any]] | None:
        """Shortest path of confirmed relationships from ``start`` to ``target``."""
        if start == target:
            return []
        queue: list[tuple[str, list[dict[str, Any]]]] = [(start, [])]
        seen = {start}
        while queue:
            current, path = queue.pop(0)
            for rel in self.relationships:
                src, dst = rel["src_table"], rel["dst_table"]
                nxt = dst if src == current else (src if dst == current else None)
                if nxt is None or nxt in seen:
                    continue
                extended = [*path, rel]
                if nxt == target:
                    return extended
                seen.add(nxt)
                queue.append((nxt, extended))
        return None


# ── Rule-based parser ───────────────────────────────────────────────────────

_AGG_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"平均|均价|客单价|avg|average|mean", re.IGNORECASE), "AVG"),
    (
        re.compile(r"多少笔|多少个|多少条|笔数|数量|个数|计数|(?:订单|用户|客户|商品|记录|行)数|count", re.IGNORECASE),  # noqa: E501
        "COUNT",
    ),
    (re.compile(r"最高|最大值|最大|max", re.IGNORECASE), "MAX"),
    (re.compile(r"最低|最小值|最小|min", re.IGNORECASE), "MIN"),
    (
        re.compile(r"总金额|金额合计|总额|总和|合计|总计|总量|总数|求和|sum|total", re.IGNORECASE),
        "SUM",
    ),
]
_INTENT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"从高到低|从低到高|降序|升序|排名|排行|top\s*\d+|前\s*\d+", re.IGNORECASE),
        "ranking",
    ),
    (
        re.compile(
            r"趋势|变化|走势|每天|每日|按天|按周|每周|每月|按月|按年|逐年|逐月", re.IGNORECASE
        ),
        "trend",
    ),
    (re.compile(r"分布|占比|比例|百分比|构成", re.IGNORECASE), "distribution"),
    (re.compile(r"对比|比较|同比|环比|差异", re.IGNORECASE), "compare"),
    (re.compile(r"哪些|明细|列表|列出|查询.*记录|清单", re.IGNORECASE), "lookup"),
]
_FORMAT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"折线图|柱状图|饼图|图表|可视化|画图|绘图|趋势图|chart", re.IGNORECASE), "chart"),
    (re.compile(r"分析报告|报告|周报|月报|report", re.IGNORECASE), "report"),
    (re.compile(r"\bcsv\b|导出表", re.IGNORECASE), "csv"),
    (re.compile(r"excel|xlsx|表格文件", re.IGNORECASE), "excel"),
    (re.compile(r"\bjson\b", re.IGNORECASE), "json"),
    (re.compile(r"摘要|总结一下|一句话|简要|概览", re.IGNORECASE), "summary"),
]
_GRAIN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"每季度|按季度|逐季", re.IGNORECASE), "quarter"),
    (re.compile(r"每周|按周|逐周", re.IGNORECASE), "week"),
    (re.compile(r"每天|每日|按天|按日|逐日|逐天", re.IGNORECASE), "day"),
    (re.compile(r"每年|按年|逐年", re.IGNORECASE), "year"),
    (re.compile(r"每月|按月|逐月", re.IGNORECASE), "month"),
]
_LIMIT_RE = re.compile(r"(?:前|top\s*)(\d+)(?:名|个|位)?", re.IGNORECASE)
# "各X的…", "每个X…", "按X…": X is a grouping concept the catalog must know.
_GROUP_PHRASE = re.compile(r"(?:各|每个|每种|按照|按)([\u4e00-\u9fa5A-Za-z_]{2,8}?)(?=的|分别|从|数量|订单|统计|分布|占比|总数|总额|金额|数|（|\(|，|,|$)")  # noqa: E501


def _month_start(d: date) -> date:
    return d.replace(day=1)


def _parse_time(question: str, today: date | None = None) -> TimeRange:
    """Extract a half-open date range (plus any grouping grain) from the question."""
    today = today or date.today()
    q = question.lower()
    grain = next((value for p, value in _GRAIN_PATTERNS if p.search(q)), "")

    def span(start: date, end: date) -> TimeRange:
        return TimeRange(start=start.isoformat(), end=end.isoformat(), grain=grain)

    match = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", q)
    if match:
        start = date(int(match[1]), int(match[2]), int(match[3]))
        return span(start, start + timedelta(days=1))
    match = re.search(r"(\d{4})年(\d{1,2})月|(\d{4})-(\d{1,2})\b", q)
    if match:
        year, month = int(match[1] or match[3]), int(match[2] or match[4])
        return span(date(year, month, 1), date(year + (month == 12), month % 12 + 1, 1))
    match = re.search(r"(\d{4})年(?!\d)", q)
    if match:
        year = int(match[1])
        return span(date(year, 1, 1), date(year + 1, 1, 1))
    match = re.search(r"(?:最近|近|过去)(\d+)天", q)
    if match:
        return span(today - timedelta(days=int(match[1])), today)
    if "上月" in q or "上个月" in q:
        return span(_month_start(_month_start(today) - timedelta(days=1)), _month_start(today))
    if "本月" in q or "这个月" in q or "当月" in q:
        nxt = date(today.year + (today.month == 12), today.month % 12 + 1, 1)
        return span(_month_start(today), nxt)
    if "昨天" in q:
        return span(today - timedelta(days=1), today)
    if "今天" in q or "今日" in q:
        return span(today, today + timedelta(days=1))
    return TimeRange(grain=grain)


def _detect_intent(question: str, has_aggregate: bool) -> str:
    for pattern, value in _INTENT_PATTERNS:
        if pattern.search(question):
            return value
    return "aggregate" if has_aggregate else "lookup"


def _detect_format(question: str) -> str:
    for pattern, value in _FORMAT_PATTERNS:
        if pattern.search(question):
            return value
    return "table"


def parse_intent(
    question: str,
    source: str,
    semantic: SemanticStore,
    ctx: SourceContext | None = None,
    today: date | None = None,
) -> AnalysisIntent:
    """Rule-based parse; every unmatched metric/dimension is reported, never assumed."""
    ctx = ctx or SourceContext(source, {}, [])
    intent = AnalysisIntent(
        question=question.strip(),
        source=source,
        time_range=_parse_time(question, today),
        output_format=_detect_format(question),
    )
    lowered = question.lower()
    ambiguities = intent.ambiguities
    dims: list[ColumnRef] = []

    # 1. Semantic-layer metrics (names, display names, aliases), longest-match
    #    first so "当年新增纸质图书" does not also pull in "纸质图书".
    reported_aliases: set[str] = set()
    spans: list[tuple[int, int]] = []
    matches: list[tuple[int, int, str, Any]] = []
    for metric in semantic.metrics_for(source):
        best_key, best_pos = "", -1
        for key in (metric.name, metric.display_name, *metric.aliases):
            pos = lowered.find(key.lower()) if key else -1
            if pos >= 0 and len(key) > len(best_key):
                best_key, best_pos = key, pos
        if best_key:
            matches.append((len(best_key), best_pos, best_key, metric))
    matches.sort(key=lambda item: (-item[0], item[1]))
    for _length, pos, matched, metric in matches:
        end = pos + len(matched)
        if any(pos < s_end and s_start < end for s_start, s_end in spans):
            continue
        unique, candidates = semantic.resolve(matched, source)
        if unique is None and len(candidates) > 1:
            if matched not in reported_aliases:
                reported_aliases.add(matched)
                spans.append((pos, end))
                ambiguities.append(
                    f"指标 '{matched}' 有歧义: " + "/".join(c.name for c in candidates)
                )
            continue
        spans.append((pos, end))
        if unique is None:
            unique = metric
        intent.metrics.append(
            MetricRef(
                term=matched,
                name=unique.name,
                expression=unique.expression,
                filters=list(unique.filters),
                grain=unique.grain,
                resolved=True,
            )
        )

    # 2. Derived measures: aggregate keyword + measure column.
    aggregate = ""
    for pattern, value in _AGG_PATTERNS:
        if pattern.search(question):
            aggregate = value
            break
    if aggregate and not intent.metrics:
        measure_cols = [
            c
            for c in ctx.columns()
            if c.is_numeric and c.role not in ("primary_key", "foreign_key", "time_dimension")
        ]
        mentioned = [c for c in measure_cols if _mentions(c, lowered)]
        measure = mentioned[0] if len(mentioned) == 1 else None
        if aggregate == "COUNT" and measure is None:
            intent.metrics.append(MetricRef(term="数量", expression="COUNT(*)", resolved=True, aggregate="COUNT"))  # noqa: E501
        elif measure is not None:
            intent.metrics.append(
                MetricRef(
                    term=measure.comment or measure.name,
                    expression=f"{aggregate}({measure.ref})",
                    resolved=True,
                    aggregate=aggregate,
                )
            )
            intent.base_table = intent.base_table or measure.table
        else:
            names = "/".join(c.ref for c in (mentioned or measure_cols)[:3])
            ambiguities.append(
                f"无法确定 '{aggregate}' 的度量字段" + (f"（候选: {names}）" if names else "")
            )

    for metric in intent.metrics:
        table = expression_table(metric.expression)
        if table:
            intent.base_table = intent.base_table or table

    # 3. Metric filters (口径) become resolved WHERE clauses.
    for metric in intent.metrics:
        for clause in metric.filters:
            parsed = _parse_filter_clause(clause)
            if parsed:
                intent.filters.append(parsed)

    # 4. Dimensions: archived columns whose business name or name appears in the question.
    used = {m.expression for m in intent.metrics}
    for column in ctx.columns():
        if column.role in ("primary_key", "time_dimension"):
            continue
        if any(column.ref in expr for expr in used):
            continue
        if _mentions(column, lowered, min_name_len=3):
            dims.append(column)
    intent.dimensions = [c.ref for c in dims]
    if dims and not intent.base_table:
        intent.base_table = dims[0].table
    if intent.metrics and not intent.base_table:
        ambiguities.append("无法确定统计所基于的表，请在问题中说明（如「订单」）")

    # 4b. "各X / 每个X / 按X" names a grouping concept; when nothing in the
    #     catalog matches X, the question cannot be answered as asked.
    for match in _GROUP_PHRASE.finditer(question):
        phrase = match[1]
        if any(p.search(phrase) for p, _ in _AGG_PATTERNS) or ctx.find_columns(phrase):
            continue
        if any(k and k in phrase for m in intent.metrics for k in (m.name, m.term)):
            continue
        ambiguities.append(f"未找到字段: {phrase}")

    # 5. Explicit filters on literal top values ("paid", "上海").
    for column in ctx.columns():
        if column.ref in intent.dimensions:
            continue
        for value in column.top_values:
            literal = value.lower()
            if len(value) >= 2 and literal in lowered and literal not in ("true", "false"):
                intent.filters.append(
                    FilterClause(term=value, column=column.ref, op="=", value=value, resolved=True)
                )
                break

    # 6. Time column: the base table's time column, or the one the user named.
    tables = [ctx.tables[intent.base_table]] if intent.base_table in ctx.tables else list(ctx.tables.values())  # noqa: E501
    named_time = next((c for t in tables for c in t.time_columns if _mentions(c, lowered)), None)
    time_column = named_time or next((t.time_columns[0] for t in tables if t.time_columns), None)
    if time_column:
        intent.time_range.column = time_column.ref

    limit = _LIMIT_RE.search(question)
    if limit:
        intent.limit = int(limit[1])

    intent.intent = _detect_intent(question, bool(intent.metrics))
    if not ctx.surveyed:
        intent.warnings.append("数据源尚未调研（survey_datasource），只能按字面解析")
    return intent


def _mentions(column: ColumnRef, lowered: str, min_name_len: int = 2) -> bool:
    """True when the question names this column via its comment or its own name."""
    if column.comment and column.comment.lower() in lowered:
        return True
    name = column.name.lower()
    if column.comment and name in column.comment.lower():
        return False  # the English name is part of the business name, not a separate mention
    return len(name) >= min_name_len and name in lowered


def expression_table(expression: str) -> str:
    match = re.search(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b", expression or "")
    return match[1] if match else ""


def _parse_filter_clause(clause: str) -> FilterClause | None:
    match = re.match(r"\s*([\w.]+)\s*(=|!=|<>|>=|<=|>|<)\s*(.+?)\s*$", clause or "")
    if not match:
        return None
    value = match[3].strip().strip("'\"")
    return FilterClause(column=match[1], op="!=" if match[2] == "<>" else match[2], value=value, resolved=True)  # noqa: E501


# ── LLM parser ──────────────────────────────────────────────────────────────

_LLM_SCHEMA = """{
  "intent": "lookup|aggregate|trend|ranking|distribution|compare",
  "metrics": [{"term": "...", "name": "<metric name or empty>", "expression": "<SQL or empty>",
                "aggregate": "SUM|COUNT|AVG|MIN|MAX|"}],
  "dimensions": ["table.column"],
  "time_range": {"start": "YYYY-MM-DD|null", "end": "YYYY-MM-DD|null", "grain": "day|month|null",
                 "column": "table.column|null"},
  "filters": [{"column": "table.column", "op": "=", "value": "..."}],
  "limit": null,
  "output_format": "table|summary|csv|json|excel|chart|report",
  "ambiguities": ["anything you could not map to the catalog"]
}"""


def catalog_digest(ctx: SourceContext, semantic: SemanticStore, source: str) -> str:
    lines = ["# Metrics (semantic layer)"]
    for metric in semantic.metrics_for(source):
        aliases = ", ".join(metric.aliases) or "-"
        lines.append(
            f"- {metric.name} ({metric.display_name}; aliases: {aliases}): "
            f"{metric.expression} filters={metric.filters} grain={metric.grain or '-'}"
        )
    lines.append("# Tables and columns")
    for table in ctx.tables.values():
        lines.append(f"## {table.name}" + (f" — {table.comment}" if table.comment else ""))
        for column in table.columns:
            extras = [column.role]
            if column.top_values:
                extras.append(f"top: {column.top_values[:5]}")
            lines.append(
                f"- {column.ref} {column.type}" + (f" — {column.comment}" if column.comment else "")
                + f" [{', '.join(extras)}]"
            )
    lines.append("# Confirmed relationships")
    for rel in ctx.relationships:
        lines.append(
            f"- {rel['src_table']}({','.join(rel['src_columns'])}) -> "
            f"{rel['dst_table']}({','.join(rel['dst_columns'])})"
        )
    if ctx.cross_source_links:
        lines.append("# Confirmed cross-source links (use cross_source_query)")
        for link in ctx.cross_source_links:
            cols_a = ",".join(link.get("columns_a") or [])
            cols_b = ",".join(link.get("columns_b") or [])
            note = f" — {link['note']}" if link.get("note") else ""
            lines.append(
                f"- {link['source_a']}.{link['table_a']}({cols_a}) ↔ "
                f"{link['source_b']}.{link['table_b']}({cols_b}){note}"
            )
    return "\n".join(lines)


def _json_block(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def intent_from_llm_json(
    data: dict[str, Any], question: str, source: str, ctx: SourceContext, semantic: SemanticStore
) -> AnalysisIntent:
    """Validate LLM JSON against the catalog: unknown columns/metrics become ambiguities."""
    rule = parse_intent(question, source, semantic, ctx)
    intent = AnalysisIntent(
        question=question.strip(),
        source=source,
        intent=str(data.get("intent") or rule.intent),
        time_range=TimeRange(
            start=(data.get("time_range") or {}).get("start") or None,
            end=(data.get("time_range") or {}).get("end") or None,
            grain=str((data.get("time_range") or {}).get("grain") or ""),
        ),
        limit=data.get("limit") if isinstance(data.get("limit"), int) else None,
        output_format=str(data.get("output_format") or rule.output_format),
        parse_method="llm",
    )
    for raw in data.get("metrics") or []:
        raw = raw if isinstance(raw, dict) else {"term": str(raw)}
        term = str(raw.get("term", "")).strip()
        name = str(raw.get("name") or "").strip()
        expression = str(raw.get("expression") or "").strip()
        metric, _candidates = semantic.resolve(name, source) if name else (None, [])
        if name and metric is None and not expression:
            intent.ambiguities.append(f"模型引用了不存在的指标 '{name}'")
            continue
        if metric is not None:
            intent.metrics.append(
                MetricRef(
                    term=term or metric.name,
                    name=metric.name,
                    expression=metric.expression,
                    filters=list(metric.filters),
                    grain=metric.grain,
                    resolved=True,
                )
            )
            for clause in metric.filters:
                parsed = _parse_filter_clause(clause)
                if parsed:
                    intent.filters.append(parsed)
            continue
        # An unresolved name with a usable expression is just a label the model
        # coined ("order_count" = COUNT(*)); validate the expression instead.
        column = _expression_column(expression, ctx)
        count_star = "COUNT(*)" in expression.upper().replace(" ", "")
        if not expression or (column is None and not count_star):
            intent.ambiguities.append(f"无法校验模型给出的度量表达式 '{expression or term}'")
            continue
        intent.metrics.append(
            MetricRef(term=term or expression, expression=expression, resolved=True,
                      aggregate=str(raw.get("aggregate") or "").upper())
        )

    for ref in data.get("dimensions") or []:
        if ctx.column(str(ref)) is not None:
            intent.dimensions.append(str(ref))
        else:
            intent.ambiguities.append(f"模型引用了不存在的维度字段 '{ref}'")
    for raw in data.get("filters") or []:
        raw = raw if isinstance(raw, dict) else {}
        ref = str(raw.get("column", "")).strip()
        if ctx.column(ref) is None:
            intent.ambiguities.append(f"模型引用了不存在的过滤字段 '{ref}'")
            continue
        intent.filters.append(
            FilterClause(
                column=ref,
                op=str(raw.get("op") or "="),
                value=str(raw.get("value", "")),
                resolved=True,
            )
        )
    time_column = str((data.get("time_range") or {}).get("column") or "").strip()
    intent.time_range.column = time_column if ctx.column(time_column) else rule.time_range.column
    if not intent.time_range.start and rule.time_range.start:
        intent.time_range = rule.time_range
    for note in data.get("ambiguities") or []:
        if str(note).strip():
            intent.ambiguities.append(str(note).strip())

    tables = [expression_table(m.expression) for m in intent.metrics]
    tables += [ref.split(".", 1)[0] for ref in intent.dimensions]
    intent.base_table = next((t for t in tables if t in ctx.tables), "")
    return intent


def _expression_column(expression: str, ctx: SourceContext) -> ColumnRef | None:
    """A derived expression is acceptable only when every ``table.column`` it names exists."""
    refs = re.findall(r"\b([A-Za-z_]\w*\.[A-Za-z_]\w*)\b", expression or "")
    if not refs:
        return None
    for ref in refs:
        if ctx.column(ref) is None:
            return None
    return ctx.column(refs[0])


async def parse_intent_with_llm(
    question: str,
    source: str,
    llm_client: Any,
    semantic: SemanticStore,
    ctx: SourceContext,
    today: date | None = None,
) -> AnalysisIntent:
    """LLM parse with rule-based fallback; never raises on a bad model response."""
    rule = parse_intent(question, source, semantic, ctx, today)
    if llm_client is None:
        return rule
    from dawu_agent.llm.base import Message

    today = today or date.today()
    prompt = (
        "你是数据分析师。把用户问题解析为 JSON（只输出 JSON）。只能引用下面列出的指标与字段，"
        "引用不到的内容写进 ambiguities，不要编造。时间范围用半开区间 [start, end)，"
        f"今天是 {today.isoformat()}。\n\n{catalog_digest(ctx, semantic, source)}\n\n"
        f"输出 schema:\n{_LLM_SCHEMA}\n\n用户问题: {question}\n数据源: {source}"
    )
    try:
        response = await llm_client.chat([Message(role="user", content=prompt)])
        data = _json_block(str(response.content))
    except Exception as e:  # noqa: BLE001 - a failed parse falls back to the rules
        rule.warnings.append(f"LLM 意图解析失败，已回退规则解析: {type(e).__name__}")
        return rule
    if data is None:
        rule.warnings.append("LLM 意图解析返回非 JSON，已回退规则解析")
        return rule
    intent = intent_from_llm_json(data, question, source, ctx, semantic)
    intent.warnings.extend(rule.warnings)
    return intent
