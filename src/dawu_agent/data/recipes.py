"""Parameterised SQL recipes (P4-3): reuse a verified multi-step solution.

A recipe is the reusable form of one successful delivery: the SQL steps with
business constants pulled out as slots (``{{upload_domain}}``), plus a
``signature`` (tables + metrics) used for type matching instead of sentence
similarity. Recipes live as YAML under ``<recipes_dir>/<source>/<name>.yaml``
so they stay human-readable and versionable next to the semantic layer.

Recipe YAML schema::

    name: library_overview
    source: smart_data
    display_name: 图书馆建设总览
    description: 单校图书馆核心指标
    keywords: [图书馆, 建设]
    status: candidate            # candidate | verified
    freshness: {max_age_days: 365}
    signature:
      tables: [DATA_D68__TSG, DATA_D68__XSSLJBQK]
      metrics: [paper_books, students_total]
    slots:
      - {name: upload_domain, type: str, from: entity.upload_domain, required: true}
      - {name: year, type: int, default: 2024}
    steps:
      - name: overview
        title: 图书馆核心指标
        sql: |
          SELECT SUM(TS) AS ... FROM DATA_D68__TSG WHERE upload_domain = {{upload_domain}}
        assertions:
          - {kind: non_empty}
    notes: [金额单位万元]
    example_values: {upload_domain: "1234567890"}

Rules enforced here (see docs/qa-latency-optimization.md §5):

* **R2 freshness** — a recipe older than ``freshness.max_age_days`` is stale and
  must not be auto-run.
* **R3 candidate → verified** — only ``verified`` recipes run automatically on
  matching questions; ``candidate`` ones need an explicit ``confirm`` from the
  caller and a verified re-run before being promoted.
* **R4 unparameterised constants** — saving scans each SQL statement for
  constants that look like business codes/entity values (quoted *or* bare
  numeric) and rejects the recipe unless they are inside an allowed slot
  default or noted as reference values. Nothing entity-specific is hardcoded in
  this module.

Execution never happens here: callers run rendered SQL through
:class:`dawu_agent.data.executor.ReadOnlyExecutor` (``run_query_recipe`` tool /
:class:`dawu_agent.data.analyst.DataAnalyst`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_SLOT_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_QUOTED_RE = re.compile(r"'([^']*)'")
_NUMERIC_RE = re.compile(r"^-?\d+(\.\d+)?$")
# A quoted literal is considered "business constant" when it is purely digits
# (school/district codes, domains) or an identifier-like value. Status words
# such as 'ok' are short and usually comparisons against enum columns.
_CODE_LIKE_RE = re.compile(r"^[0-9A-Za-z:_-]{4,}$")
# Bare numeric literals bind a value just as hard as quoted ones
# (``upload_domain = 1234567890``), so R1/R4 must see them too. Identifiers
# (``DATA_D68__TSG``) and decimals are excluded by the look-around; pagination
# counts are structural, not business constants.
_BARE_NUMBER_RE = re.compile(r"(?<![\w.$])(\d{4,})(?![\w.])")
_PAGINATION_RE = re.compile(r"\b(?:LIMIT|OFFSET|TOP)\s+\d+", re.IGNORECASE)

_RECIPE_STATUSES = {"candidate", "verified"}


class RecipeValidationError(ValueError):
    """A recipe YAML violates the schema or the R4 guard."""


@dataclass
class Slot:
    """One placeholder: name, SQL type and how to resolve it."""

    name: str
    type: str = "str"  # str | int | float | date | ident
    from_: str = ""  # entity.<key> | intent.entities.<key> | literal | date_range
    required: bool = True
    default: Any = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "type": self.type,
            "from": self.from_,
            "required": self.required,
            "description": self.description,
        }
        if self.default is not None:
            out["default"] = self.default
        return out


@dataclass
class RecipeStep:
    """One SQL statement of a recipe."""

    name: str
    title: str = ""
    sql: str = ""
    assertions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "sql": self.sql,
            "assertions": self.assertions,
        }


@dataclass
class QueryRecipe:
    """Parameterised SQL solution ready for reuse."""

    name: str
    source: str
    display_name: str = ""
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    status: str = "candidate"
    signature: dict[str, Any] = field(default_factory=dict)
    slots: list[Slot] = field(default_factory=list)
    steps: list[RecipeStep] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    freshness: dict[str, Any] = field(default_factory=dict)
    example_values: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    version: int = 1

    @property
    def tables(self) -> list[str]:
        return [str(t) for t in (self.signature.get("tables") or [])]

    @property
    def metrics(self) -> list[str]:
        return [str(m) for m in (self.signature.get("metrics") or [])]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "display_name": self.display_name,
            "description": self.description,
            "keywords": self.keywords,
            "status": self.status,
            "signature": self.signature,
            "slots": [s.to_dict() for s in self.slots],
            "steps": [s.to_dict() for s in self.steps],
            "notes": self.notes,
            "freshness": self.freshness,
            "example_values": self.example_values,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "version": self.version,
        }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slot_literal(value: Any, slot_type: str) -> str:
    """Render a slot value as a SQL literal according to its declared type."""
    kind = (slot_type or "str").lower()
    if kind in {"int", "integer"}:
        return str(int(value))
    if kind in {"float", "number", "decimal"}:
        return str(float(value))
    if kind == "ident":
        text = str(value)
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", text):
            raise RecipeValidationError(f"unsafe identifier value: {text!r}")
        return text
    # str/date: single-quote and escape
    return "'" + str(value).replace("\\", "\\\\").replace("'", "''") + "'"


def render_sql(sql: str, slots: list[Slot], values: dict[str, Any]) -> str:
    """Fill ``{{slot}}`` placeholders with typed SQL literals.

    Raises :class:`RecipeValidationError` when a required slot has no value.
    Unknown placeholders are left untouched so SQLGuard can reject them later.
    """
    by_name = {s.name: s for s in slots}

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        slot = by_name.get(name)
        if slot is None:
            return match.group(0)
        if name in values and values[name] not in (None, ""):
            return slot_literal(values[name], slot.type)
        if slot.default is not None:
            return slot_literal(slot.default, slot.type)
        if slot.required:
            raise RecipeValidationError(f"recipe slot '{name}' has no value")
        return match.group(0)

    return _SLOT_RE.sub(_replace, sql)


def sql_literals(sql: str) -> list[str]:
    """Every constant value a statement pins: quoted literals and bare numbers.

    Numbers inside quotes are reported once (as the quoted text), and
    ``LIMIT`` / ``OFFSET`` / ``TOP`` counts are excluded — they are structural,
    not business constants. Shared by the R4 save guard and the R1 reuse guard.
    """
    text = sql or ""
    literals = [literal.strip() for literal in _QUOTED_RE.findall(text)]
    bare_source = _PAGINATION_RE.sub(" ", _QUOTED_RE.sub("''", text))
    literals.extend(_BARE_NUMBER_RE.findall(bare_source))
    return [literal for literal in literals if literal]


def scan_unparameterised(sql: str, allowed_values: set[str] | None = None) -> list[str]:
    """R4 guard: list literals that look like un-slotified constants.

    Parameters are checked at the *template* level: any placeholder makes the
    statement parameterised, but constants still present in the SQL are checked
    for code-like values (pure digits or long identifiers) such as a school code
    or upload domain — quoted or not. ``allowed_values`` holds values explicitly
    declared as slot defaults so they are not flagged.
    """
    allowed = {str(v) for v in (allowed_values or set())}
    hits: list[str] = []
    for text in sql_literals(sql):
        if text in allowed:
            continue
        numeric_code = bool(_NUMERIC_RE.match(text)) and len(text) >= 4
        identifier_code = (
            bool(_CODE_LIKE_RE.match(text)) and len(text) >= 6 and not text.isalpha()
        )
        if numeric_code or identifier_code:
            hits.append(text)
    # de-duplicate, keep order
    seen: set[str] = set()
    unique: list[str] = []
    for item in hits:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


class RecipeStore:
    """Load/save recipe YAML files under ``<recipes_dir>/<source>/<name>.yaml``."""

    def __init__(self, recipes_dir: str | Path) -> None:
        self.recipes_dir = Path(recipes_dir)

    # ── CRUD ──────────────────────────────────────────────────────────

    def recipes(self, source: str = "", include_candidates: bool = True) -> list[QueryRecipe]:
        if not self.recipes_dir.exists():
            return []
        result: list[QueryRecipe] = []
        for path in sorted(self.recipes_dir.glob("*/*.yaml")):
            try:
                recipe = self.load(path)
            except (yaml.YAMLError, RecipeValidationError, OSError) as e:  # noqa: BLE001
                logger.warning("recipes.bad_file", extra={"path": str(path), "error": str(e)})
                continue
            if recipe is None:
                continue
            if source and recipe.source != source:
                continue
            if not include_candidates and recipe.status != "verified":
                continue
            result.append(recipe)
        return result

    def get(self, name: str, source: str = "") -> QueryRecipe | None:
        for recipe in self.recipes(source):
            if recipe.name == name:
                return recipe
        return None

    def load(self, path: Path) -> QueryRecipe | None:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            return None
        name = str(data.get("name", "") or "").strip()
        steps_raw = data.get("steps") or []
        if not name or not isinstance(steps_raw, list) or not steps_raw:
            return None
        source = str(data.get("source", "") or "").strip() or path.parent.name
        slots: list[Slot] = []
        for raw in data.get("slots") or []:
            if not isinstance(raw, dict) or not raw.get("name"):
                continue
            slots.append(
                Slot(
                    name=str(raw["name"]),
                    type=str(raw.get("type", "str") or "str"),
                    from_=str(raw.get("from", "") or ""),
                    required=bool(raw.get("required", True)),
                    default=raw.get("default"),
                    description=str(raw.get("description", "") or ""),
                )
            )
        steps: list[RecipeStep] = []
        for idx, raw in enumerate(steps_raw):
            if not isinstance(raw, dict):
                continue
            steps.append(
                RecipeStep(
                    name=str(raw.get("name", f"step{idx + 1}")),
                    title=str(raw.get("title", "") or ""),
                    sql=str(raw.get("sql", "") or "").strip(),
                    assertions=[
                        a for a in (raw.get("assertions") or []) if isinstance(a, dict)
                    ],
                )
            )
        created_at = str(data.get("created_at", "") or "")
        updated_at = str(data.get("updated_at", "") or "")
        if not created_at or not updated_at:
            # 手写 YAML 常缺时间戳：回落文件 mtime。否则 is_fresh 会判它过期，
            # plan_from_recipe / run_query_recipe 随即 mark_stale 把它降级并重写文件。
            try:
                stamp = datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                ).isoformat(timespec="seconds")
            except OSError:
                stamp = ""
            created_at = created_at or stamp
            updated_at = updated_at or stamp
        return QueryRecipe(
            name=name,
            source=source,
            display_name=str(data.get("display_name", "") or ""),
            description=str(data.get("description", "") or ""),
            keywords=[str(k) for k in (data.get("keywords") or [])],
            status=str(data.get("status", "candidate") or "candidate"),
            signature=dict(data.get("signature") or {}),
            slots=slots,
            steps=steps,
            notes=[str(n) for n in (data.get("notes") or [])],
            freshness=dict(data.get("freshness") or {}),
            example_values=dict(data.get("example_values") or {}),
            created_at=created_at,
            updated_at=updated_at,
            version=int(data.get("version", 1) or 1),
        )

    def save(self, recipe: QueryRecipe) -> Path:
        """Validate and persist one recipe; R4 guard runs before writing."""
        if not recipe.name or not recipe.steps:
            raise RecipeValidationError("recipe needs a 'name' and at least one step")
        if recipe.status not in _RECIPE_STATUSES:
            raise RecipeValidationError(
                f"recipe '{recipe.name}': status must be one of {sorted(_RECIPE_STATUSES)}"
            )
        defaults = {str(s.default) for s in recipe.slots if s.default is not None}
        for step in recipe.steps:
            if not step.sql:
                raise RecipeValidationError(
                    f"recipe '{recipe.name}': step '{step.name}' has no sql"
                )
            flagged = scan_unparameterised(step.sql, defaults)
            if flagged:
                raise RecipeValidationError(
                    f"recipe '{recipe.name}' step '{step.name}': unparameterised literals "
                    f"{flagged} — turn them into slots ({{{{name}}}}) before saving"
                )
        now = _now_iso()
        recipe.created_at = recipe.created_at or now
        recipe.updated_at = now
        folder = self.recipes_dir / (recipe.source or "_shared")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{_safe_name(recipe.name)}.yaml"
        path.write_text(
            yaml.safe_dump(recipe.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return path

    def delete(self, name: str, source: str = "") -> bool:
        for path in sorted(self.recipes_dir.glob("*/*.yaml")):
            if path.stem != name:
                continue
            if source and path.parent.name != source:
                continue
            path.unlink()
            return True
        return False

    def mark_stale(self, recipe: QueryRecipe, reason: str) -> QueryRecipe:
        """R2: freshness check failed — keep the recipe but require re-verification."""
        recipe.status = "candidate"
        note = f"stale: {reason}"
        if note not in recipe.notes:
            recipe.notes.append(note)
        try:
            self.save(recipe)
        except RecipeValidationError as e:
            # 降级是尽力而为：写盘失败（目录不可写 / R4 复检不过）不能打断规划与
            # 执行链路；内存里的 candidate 状态已经足够阻止自动复用。
            # 校验错误的消息里会带上未槽位化的字面量（可能是学校编码等业务值），
            # 只记异常类型，不把业务值写进日志。
            logger.warning(
                "recipes.mark_stale_save_failed",
                extra={"recipe": recipe.name, "error": type(e).__name__},
            )
        except OSError as e:
            logger.warning(
                "recipes.mark_stale_save_failed",
                extra={"recipe": recipe.name, "error": f"{type(e).__name__}: {e.strerror}"},
            )
        return recipe

    # ── Matching ──────────────────────────────────────────────────────

    def match(
        self,
        question: str,
        source: str,
        *,
        tables: list[str] | None = None,
        metric_names: list[str] | None = None,
        include_candidates: bool = False,
    ) -> list[QueryRecipe]:
        """Rank recipes by type signature (keywords + tables/metrics), not sentences."""
        text = (question or "").lower()
        table_set = {t.lower() for t in (tables or [])}
        metric_set = {m.lower() for m in (metric_names or [])}
        scored: list[tuple[float, QueryRecipe]] = []
        for recipe in self.recipes(source):
            if recipe.status != "verified" and not include_candidates:
                continue
            score = 0.0
            for keyword in recipe.keywords:
                if keyword and keyword.lower() in text:
                    score += 2.0
            if table_set and recipe.tables:
                overlap = table_set & {t.lower() for t in recipe.tables}
                if overlap:
                    score += 1.0 * len(overlap) / len(recipe.tables)
            if metric_set and recipe.metrics:
                overlap = metric_set & {m.lower() for m in recipe.metrics}
                if overlap:
                    score += 1.5 * len(overlap) / len(recipe.metrics)
            if score > 0:
                scored.append((score, recipe))
        scored.sort(key=lambda item: (-item[0], item[1].name))
        return [recipe for _score, recipe in scored]

    # ── Freshness ─────────────────────────────────────────────────────

    @staticmethod
    def is_fresh(recipe: QueryRecipe, now: datetime | None = None) -> tuple[bool, str]:
        """R2: check ``freshness.max_age_days`` against ``updated_at``."""
        max_age = recipe.freshness.get("max_age_days")
        if max_age is None:
            return True, ""
        try:
            limit = timedelta(days=int(max_age))
        except (TypeError, ValueError):
            return True, ""
        stamp = recipe.updated_at or recipe.created_at
        if not stamp:
            return False, "missing updated_at"
        try:
            updated = datetime.fromisoformat(stamp)
        except ValueError:
            return False, f"bad updated_at: {stamp}"
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        moment = now or datetime.now(timezone.utc)
        if moment - updated > limit:
            return False, f"older than {max_age} days"
        return True, ""


def _safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
