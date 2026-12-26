"""Semantic completion: roles, PII flags, business names and doc fusion.

Two complementary sources of semantics:

1. **Rules** (always available) — column names and types are classified into
   roles (primary_key / foreign_key / measure / dimension / time_dimension /
   attribute) and flagged as PII by name patterns. Deterministic and cheap.
2. **Documentation** (hot start) — data-dictionary documents under
   ``knowledge/<source>/`` are fused in: lines like ``orders.amount: 订单金额``
   fill empty column comments, and conflicts with live metadata are reported
   instead of silently overwritten.

An optional LLM pass (:func:`llm_tag_tables`) can propose business names and
aliases; it augments the rule output but is never required for the pipeline
to complete.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dawu_agent.data.dialects.base import ColumnMeta, TableMeta

# ── Rule-based classification ──────────────────────────────────────────────

_PII_PATTERNS = re.compile(
    r"(phone|mobile|tel|email|passwd|password|pwd|id_card|idcard|identity|"
    r"card_no|bank_card|salary|address|手机|电话|邮箱|密码|身份证|银行卡|地址|薪酬)",
    re.IGNORECASE,
)
_TIME_PATTERNS = re.compile(
    r"(time|date|_at$|_dt$|day|month|year|created|updated|时间|日期)", re.IGNORECASE
)
_MEASURE_HINT = re.compile(
    r"(amount|qty|quantity|count|total|price|cost|fee|金额|数量|价格|费用)", re.IGNORECASE
)


@dataclass
class SemanticTags:
    """Rule-derived semantics for one column."""

    role: str = "attribute"
    pii: bool = False
    business_name: str = ""


@dataclass
class TableSemantics:
    """Semantics for one table: per-column tags plus doc/conflict evidence."""

    roles: dict[str, str] = field(default_factory=dict)
    pii: dict[str, bool] = field(default_factory=dict)
    business_names: dict[str, str] = field(default_factory=dict)
    doc_comments: dict[str, str] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)


def classify_column(table: TableMeta, column: ColumnMeta) -> SemanticTags:
    """Classify one column by name/type into a role + PII flag."""
    name = column.name.lower()
    type_name = column.type.upper()
    role = "attribute"
    if column.primary_key:
        role = "primary_key"
    elif column.foreign_key or re.search(r"(_id|_no|_code|_key)$", name):
        role = "foreign_key"
    elif _TIME_PATTERNS.search(column.name):
        role = "time_dimension"
    elif "INT" in type_name or any(
        token in type_name for token in ("REAL", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC")
    ):
        role = "measure" if _MEASURE_HINT.search(column.name) else "dimension"
    elif any(token in type_name for token in ("CHAR", "TEXT", "STRING", "VARCHAR")):
        role = (
            "dimension"
            if column.name.lower().endswith(("_type", "_status", "type", "status"))
            else "attribute"
        )
    return SemanticTags(role=role, pii=bool(_PII_PATTERNS.search(column.name)))


def tag_table(table: TableMeta) -> TableSemantics:
    """Apply rule-based tags to every column of one table."""
    semantics = TableSemantics()
    for column in table.columns:
        tags = classify_column(table, column)
        semantics.roles[column.name] = tags.role
        semantics.pii[column.name] = tags.pii
        semantics.business_names[column.name] = column.name
    return semantics


# ── Documentation fusion (hot start) ───────────────────────────────────────

_DOC_LINE = re.compile(r"^[-*\s]*([A-Za-z_][\w]*)\.([A-Za-z_]\w*)\s*[:：]\s*(.+)$")


def load_knowledge_snippets(knowledge_dir: str | Path, source: str) -> list[dict[str, str]]:
    """Load data-dictionary lines from ``knowledge/<source>/*.md|txt`` files."""
    directory = Path(knowledge_dir) / source
    snippets: list[dict[str, str]] = []
    if not directory.is_dir():
        return snippets
    for path in sorted(directory.glob("*.md")) + sorted(directory.glob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            match = _DOC_LINE.match(line.strip())
            if match:
                snippets.append(
                    {
                        "table": match.group(1),
                        "column": match.group(2),
                        "description": match.group(3).strip(),
                        "file": path.name,
                    }
                )
    return snippets


def fuse_documentation(
    tables: list[TableMeta], snippets: list[dict[str, str]]
) -> tuple[dict[tuple[str, str], str], list[str]]:
    """Map ``table.column: description`` snippets onto tables.

    Returns ``(doc_comments, conflicts)``: existing non-empty comments win,
    and a differing doc description is reported as a conflict, never applied.
    """
    by_column: dict[tuple[str, str], ColumnMeta] = {}
    for table in tables:
        for column in table.columns:
            by_column[(table.name, column.name)] = column

    doc_comments: dict[tuple[str, str], str] = {}
    conflicts: list[str] = []
    for snippet in snippets:
        key = (snippet["table"], snippet["column"])
        column = by_column.get(key)
        if column is None:
            continue
        if column.comment and column.comment.strip() != snippet["description"].strip():
            conflicts.append(
                f"{key[0]}.{key[1]}: doc='{snippet['description']}' vs db='{column.comment}'"
            )
            continue
        doc_comments[key] = snippet["description"]
    return doc_comments, conflicts


# ── Optional LLM augmentation ──────────────────────────────────────────────

async def llm_tag_tables(llm_client: Any, tables: list[TableMeta]) -> dict[str, dict[str, str]]:
    """Ask the LLM for business names/aliases per table (best effort).

    Returns ``{table_name: {"business_name": ..., "aliases": "a,b"}}``; any
    failure yields an empty dict so the survey never depends on the LLM.
    """
    if llm_client is None or not tables:
        return {}
    lines = []
    for table in tables:
        columns = ", ".join(c.name for c in table.columns[:30])
        lines.append(f"{table.schema + '.' if table.schema else ''}{table.name}({columns})")
    prompt = (
        "For each table below, propose a concise business name (Chinese) and up to 3 "
        "aliases, one line per table, format: table_name | business_name | alias1,alias2\n"
        + "\n".join(lines)
    )
    try:
        response = await llm_client.chat(prompt)
    except Exception:
        return {}
    out: dict[str, dict[str, str]] = {}
    for line in str(response).splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2 and parts[0]:
            out[parts[0]] = {
                "business_name": parts[1],
                "aliases": parts[2] if len(parts) > 2 else "",
            }
    return out
