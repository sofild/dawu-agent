"""链路 B orchestration: question → intent → availability → plan → execute/verify → deliver.

:class:`DataAnalyst` glues the P1–P6 steps into one call and makes the honesty
rules explicit:

- an **unsatisfiable** question is answered with *why* and *what is missing*
  (and registered as a DataGap) — never with a plausible-looking number;
- a **blocked** question lists the one action the user must take first;
- every executed query is guarded by the read-only executor and then checked
  against the plan's assertions (grain / fan-out / sum consistency); a failed
  assertion triggers at most ``max_replans`` re-plans through the LLM before the
  analyst reports failure rather than a wrong figure;
- without an LLM the analyst still answers the rule-compilable shape and, for
  the rest, returns the constrained SQL brief so the agent's own model can
  write the SQL and call back with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dawu_agent.data.availability import check_availability
from dawu_agent.data.intent import (
    FilterClause,
    SourceContext,
    parse_intent,
    parse_intent_with_llm,
)
from dawu_agent.data.planner import (
    QueryPlan,
    build_llm_context,
    generate_sql_with_llm,
    is_metric_alias,
    plan_query,
)


@dataclass
class AnalysisResult:
    """Everything known about one answered (or refused) question."""

    question: str
    source: str
    status: str  # answered | unsatisfiable | blocked | needs_llm | failed | needs_source
    intent: dict[str, Any] = field(default_factory=dict)
    availability: dict[str, Any] = field(default_factory=dict)
    plan: dict[str, Any] = field(default_factory=dict)
    sql: str | None = None
    rows: list[dict[str, Any]] | None = None
    columns: list[str] = field(default_factory=list)
    run: dict[str, Any] | None = None
    assertions: list[dict[str, Any]] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    knowledge: list[dict[str, Any]] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    llm_brief: str = ""
    gap_id: int | None = None

    def explain(self) -> str:
        """Human-readable reason for a non-answered status."""
        availability = self.availability
        if self.status == "unsatisfiable":
            missing = availability.get("missing") or []
            actions = availability.get("actions") or []
            text = "当前数据无法回答这个问题。"
            if missing:
                text += "缺少: " + "; ".join(missing) + "。"
            return text + ("建议: " + "; ".join(actions) if actions else "")
        if self.status == "blocked":
            actions = availability.get("actions") or []
            return "需要先处理以下事项才能回答: " + "; ".join(actions)
        if self.status == "needs_llm":
            return "该问题超出规则可编译范围，需要模型根据上下文编写 SQL（见 llm_brief）。"
        if self.status == "needs_source":
            return self.notes[0] if self.notes else "请指定数据源。"
        if self.status == "failed":
            detail = "; ".join(a.get("detail", "") for a in self.assertions if not a.get("passed"))
            fallback = self.notes[-1] if self.notes else "unknown"
            return "查询未能通过校验: " + (detail or fallback)
        return ""

    def to_dict(self, include_rows: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "question": self.question,
            "source": self.source,
            "sql": self.sql,
            "tables": self.tables,
            "notes": self.notes,
            "assertions": self.assertions,
            "attempts": [a for a in self.attempts if a.get("origin")],
            "knowledge": [k["ref"] for k in self.knowledge],
            "availability": self.availability,
            "intent": self.intent,
            "plan": {k: v for k, v in self.plan.items() if k != "intent"},
        }
        if self.run:
            data["run"] = self.run
        if self.llm_brief:
            data["llm_brief"] = self.llm_brief
        if self.gap_id is not None:
            data["gap_id"] = self.gap_id
        if include_rows and self.rows is not None:
            data["rows"] = self.rows
            data["columns"] = self.columns
        return data


class DataAnalyst:
    """Runs 链路 B against a :class:`DataSubsystem`-like stack."""

    def __init__(
        self,
        catalog: Any,
        executor: Any,
        semantic: Any,
        knowledge: Any,
        llm_client: Any = None,
        max_replans: int = 3,
        entity_resolver: Any = None,
        recipe_store: Any = None,
    ) -> None:
        self.catalog = catalog
        self.executor = executor
        self.semantic = semantic
        self.knowledge = knowledge
        self.llm_client = llm_client
        self.max_replans = max_replans
        self.entity_resolver = entity_resolver
        self.recipe_store = recipe_store

    @classmethod
    def from_subsystem(cls, subsystem: Any, llm_client: Any = None) -> DataAnalyst:
        return cls(
            subsystem.catalog,
            subsystem.executor,
            subsystem.semantic,
            subsystem.knowledge,
            llm_client=getattr(subsystem, "llm", None) or llm_client,
            entity_resolver=getattr(subsystem, "entity_resolver", None),
            recipe_store=getattr(subsystem, "recipe_store", None),
        )

    # ── Pipeline ───────────────────────────────────────────────────────

    async def answer(
        self,
        question: str,
        source: str = "",
        output_format: str = "",
        sql: str | None = None,
        register_gap: bool = True,
        execute: bool = True,
    ) -> AnalysisResult:
        """Answer one question end to end.

        ``sql`` lets the agent's own model supply the statement (it is still
        guarded and asserted); ``output_format`` overrides the intent's request.
        With ``execute=False`` the pipeline stops after the availability check
        and ``status`` is that check's verdict (direct | derivable | blocked |
        unsatisfiable) — nothing is planned or run.
        """
        question = (question or "").strip()
        result = AnalysisResult(question=question, source=source, status="failed")
        source = await self._resolve_source(source)
        if source is None:
            result.status = "needs_source"
            result.notes.append("请指定数据源 (source)。可用数据源见 list_sources。")
            return result
        result.source = source

        ctx = SourceContext.load(self.catalog, source)
        intent = await self._parse(question, source, ctx)
        if output_format:
            intent.output_format = output_format
        await self._resolve_entities(intent, ctx, result)
        result.intent = intent.to_dict()

        availability = check_availability(intent, ctx, self.semantic)
        result.availability = availability.to_dict()
        result.tables = availability.required_tables
        self._note_conventions(result, intent)
        if availability.status == "unsatisfiable":
            result.status = "unsatisfiable"
            if register_gap:
                result.gap_id = self.catalog.add_data_gap(
                    request=question,
                    source_name=source,
                    missing="; ".join(availability.missing) or "; ".join(availability.reasons),
                    action="; ".join(availability.actions),
                )
            return result
        if availability.status == "blocked":
            result.status = "blocked"
            return result
        result.notes.extend(availability.warnings)
        if not execute:
            result.status = availability.status
            return result

        plan = self._plan(intent, ctx, sql)
        result.plan = plan.to_dict()
        result.notes.extend(plan.notes)
        if plan.needs_llm and not self.llm_client:
            result.status = "needs_llm"
            result.llm_brief = self._brief(plan, ctx)
            return result

        knowledge_hits = self.knowledge.search(question, source=source, top_k=3) if self.knowledge else []  # noqa: E501
        result.knowledge = knowledge_hits
        return await self._execute_and_verify(result, intent, ctx, plan)

    # ── Steps ──────────────────────────────────────────────────────────

    async def _resolve_source(self, source: str) -> str | None:
        connectable = {s["name"] for s in self.executor.manager.list_sources()}
        archived = {s["name"] for s in self.catalog.list_sources()}
        if source:
            if source in connectable or source in archived:
                return source
            return None
        if len(connectable) == 1:
            return next(iter(connectable))
        return next(iter(archived)) if len(archived) == 1 else None

    async def _parse(self, question: str, source: str, ctx: SourceContext):
        if self.llm_client is None:
            return parse_intent(question, source, self.semantic, ctx)
        return await parse_intent_with_llm(question, source, self.llm_client, self.semantic, ctx)

    async def _resolve_entities(self, intent, ctx: SourceContext, result: AnalysisResult) -> None:
        """P4-1: attach dictionary codes for the entity named in the question.

        Failures are non-fatal: without a resolution the normal planning path is
        unchanged, it simply has to discover the mapping itself.
        """
        if self.entity_resolver is None:
            return
        try:
            resolved = await self.entity_resolver.resolve(intent.question, source=intent.source)
        except Exception as e:  # noqa: BLE001 - entity lookup must never break answering
            result.notes.append(f"实体解析失败（忽略）: {type(e).__name__}: {e}")
            return
        if resolved is None:
            return
        values = {k: v for k, v in resolved.values.items() if v not in (None, "")}
        intent.entities = dict(values)
        result.notes.append(
            "实体解析: "
            + ", ".join(f"{k}={v}" for k, v in values.items())
            + (f"（候选: {'/'.join(resolved.candidates)}）" if len(resolved.candidates) > 1 else "")
        )
        try:
            universe = await self.entity_resolver.known_values(resolved.mapping)
        except Exception:  # noqa: BLE001 - R1 guard is best-effort
            universe = set()
        if universe:
            intent.entities["_universe"] = sorted(universe)
        # 实体名过滤条件（字典表上的 school_name = '某某大学'）在拿到编码后是多余的，
        # 反而会强制一次未必存在的 JOIN；用编码过滤取代它。
        base = intent.base_table
        kept: list[Any] = []
        for clause in intent.filters:
            table = clause.column.split(".", 1)[0] if clause.column else ""
            if clause.value == resolved.name and table and table != base:
                continue
            kept.append(clause)
        if len(kept) != len(intent.filters):
            intent.filters = kept
            result.notes.append(f"实体名过滤条件已合并为编码过滤: {resolved.name}")
        # Same-named columns on the base table become 口径 filters automatically,
        # so a resolved code actually constrains the query.
        if not base or base not in ctx.tables:
            return
        columns = {c.name.lower(): c.name for c in ctx.tables[base].columns}
        existing = {c.column for c in intent.filters}
        for key, value in values.items():
            if key == "entity_name":
                continue
            column = columns.get(key.lower())
            ref = f"{base}.{column}" if column else ""
            if not column or ref in existing:
                continue
            intent.filters.append(
                FilterClause(term=key, column=ref, op="=", value=str(value), resolved=True)
            )
            existing.add(ref)

    def _plan(self, intent, ctx: SourceContext, sql: str | None) -> QueryPlan:
        if sql:
            plan = plan_query(intent, ctx, self.catalog)
            plan.sql = sql.strip().rstrip(";")
            plan.origin = "agent"
            plan.reused_query_id = None
            # The agent's SQL has no compiled plan, so only emptiness is checkable.
            plan.assertions = [{"kind": "non_empty"}]
            plan.fallback = "report"
            return plan
        return plan_query(intent, ctx, self.catalog, recipes=self.recipe_store)

    def _brief(self, plan: QueryPlan, ctx: SourceContext) -> str:
        similar = self.catalog.find_similar_queries(plan.question, plan.source)
        knowledge_text = self.knowledge.render(plan.question, plan.source) if self.knowledge else ""
        return build_llm_context(
            plan, ctx, self.semantic, self._dialect(plan.source), knowledge_text, similar
        )

    def _dialect(self, source: str) -> str:
        try:
            return self.executor.manager.get_source(source).url.split(":", 1)[0]
        except Exception:  # noqa: BLE001 - dialect hint only
            return ""

    def _note_conventions(self, result: AnalysisResult, intent) -> None:
        for metric in intent.metrics:
            if metric.name:
                scope = f" WHERE {' AND '.join(metric.filters)}" if metric.filters else ""
                result.notes.append(f"口径: {metric.name} = {metric.expression}{scope}")
            elif metric.expression:
                result.notes.append(f"口径: {metric.term} = {metric.expression}（未在语义层定义）")

    async def _execute_and_verify(
        self, result: AnalysisResult, intent, ctx: SourceContext, plan: QueryPlan
    ) -> AnalysisResult:
        attempts = 0
        current = plan
        last_error = ""
        while attempts <= self.max_replans:
            attempts += 1
            sql = current.sql
            if sql is None:
                if self.llm_client is None:
                    # 配方回退后可能落到需要模型写 SQL 的分支，此时如实报告。
                    result.status = "needs_llm"
                    result.llm_brief = self._brief(current, ctx)
                    return result
                generated, raw = await generate_sql_with_llm(
                    current, self.llm_client, self._brief(current, ctx)
                )
                sql = generated
                if sql is None:
                    result.attempts.append({"origin": "llm", "error": raw[:300]})
                    break
            outcome = await self.executor.execute_async(result.source, sql)
            attempt: dict[str, Any] = {"origin": current.origin, "sql": sql, "ok": outcome.ok}
            if not outcome.ok:
                attempt["error"] = outcome.error
                last_error = outcome.error
                result.attempts.append(attempt)
                if current.origin == "recipe":
                    current = self._fallback_from_recipe(current, ctx, result)
                    continue
                if self.llm_client is None or attempts > self.max_replans:
                    break
                current = self._replan(current, outcome.error)
                continue
            result.attempts.append(attempt)
            result.sql = sql
            result.run = {
                "run_id": outcome.run_id,
                "row_count": outcome.row_count,
                "elapsed_ms": outcome.elapsed_ms,
                "spilled_path": outcome.spilled_path,
                "truncated": outcome.truncated,
            }
            result.rows = outcome.rows
            result.columns = list(outcome.columns or [])
            if not outcome.truncated and outcome.spilled_path:
                result.notes.append(f"完整结果已落盘: {outcome.spilled_path}")
            result.assertions = await self._verify(current, outcome.rows, result.source)
            blocking = [
                a for a in result.assertions if not a["passed"] and a["kind"] != "non_empty"
            ]
            if not blocking:
                result.status = "answered"
                if any(a["kind"] == "non_empty" and not a["passed"] for a in result.assertions):
                    result.notes.append("结果为空：条件范围内没有数据")
                return result
            result.attempts[-1]["assertions_failed"] = [a["kind"] for a in blocking]
            if current.origin == "recipe":
                current = self._fallback_from_recipe(current, ctx, result)
                continue
            if self.llm_client is None or attempts > self.max_replans:
                break
            current = self._replan(
                current, "; ".join(a["detail"] for a in blocking)
            )
        result.status = "failed"
        if last_error:
            result.notes.append(f"执行失败: {last_error}")
        return result

    def _fallback_from_recipe(
        self, plan: QueryPlan, ctx: SourceContext, result: AnalysisResult
    ) -> QueryPlan:
        """配方未通过校验 → 回退正常链路（不再用配方，避免来回打转）。"""
        result.notes.append(f"配方 {plan.recipe_name} 未通过校验，已回退正常链路")
        fallback = plan_query(plan.intent, ctx, self.catalog, recipes=None)
        fallback.notes = [*plan.notes, "配方回退: 走规则/模型链路", *fallback.notes]
        result.plan = fallback.to_dict()
        return fallback

    def _replan(self, plan: QueryPlan, feedback: str) -> QueryPlan:
        # Join-derived assertions belong to the plan that chose those joins; a
        # re-written statement only has to come back non-empty.
        fresh = QueryPlan(
            question=plan.question,
            source=plan.source,
            intent=plan.intent,
            sql=None,
            tables=plan.tables,
            joins=plan.joins,
            assertions=[{"kind": "non_empty"}],
            fallback="report",
            origin="llm",
            notes=[*plan.notes, f"重规划原因: {feedback}"],
        )
        fresh.intent.warnings.append(f"上一次尝试失败: {feedback}")
        return fresh

    async def _verify(self, plan: QueryPlan, rows: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:  # noqa: E501
        """Run the plan's assertions against the executed result."""
        outcomes: list[dict[str, Any]] = []
        for assertion in plan.assertions:
            kind = assertion["kind"]
            if kind == "non_empty":
                outcomes.append(
                    {"kind": kind, "passed": bool(rows), "detail": "" if rows else "结果为空"}
                )
            elif kind == "grain_no_fanout":
                base = await self.executor.execute_async(source, assertion["base_count_sql"])
                joined = await self.executor.execute_async(source, assertion["joined_count_sql"])
                passed = base.ok and joined.ok and base.rows == joined.rows
                outcomes.append(
                    {
                        "kind": kind,
                        "passed": passed,
                        "detail": ""
                        if passed
                        else f"JOIN 后行数变化 {base.rows} -> {joined.rows}，存在扇出",
                    }
                )
            elif kind == "sum_consistency":
                total = await self.executor.execute_async(source, assertion["total_sql"])
                groups = rows or []
                first = groups[0] if groups else {}
                metric = next((c for c in first if is_metric_alias(c)), None)
                total_value = None
                if total.ok and total.rows:
                    total_value = next(iter(total.rows[0].values()), None)
                numeric = (int, float)
                group_sum = sum(r[metric] for r in groups if isinstance(r.get(metric), numeric))
                passed = isinstance(total_value, numeric) and abs(total_value - group_sum) < 1e-6
                outcomes.append(
                    {
                        "kind": kind,
                        "passed": passed,
                        "detail": "" if passed else f"分组合计 {group_sum} != 总计 {total_value}",
                    }
                )
        return outcomes
