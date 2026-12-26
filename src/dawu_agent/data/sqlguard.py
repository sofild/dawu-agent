"""SQL static validation (sqlglot-based) — the write-prevention layer.

Rule chain (all must pass before a statement reaches the executor):

1. Parseable as exactly one statement.
2. Root node is a SELECT (WITH…SELECT and UNION included). Everything else —
   DDL, DML, PRAGMA, COPY, VACUUM — is rejected by type, not by pattern.
3. No deny-listed functions (sleep, file access, command execution, …).
4. No SELECT … INTO (creates tables on some engines).
5. Every referenced table must be known to the catalog when a resolver is
   provided; unknown tables are rejected and column mismatches warn.
6. A LIMIT is enforced: missing → auto-wrapped; present but above the cap →
   rewritten down to the cap.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

# Functions that stall the server, touch the filesystem or execute commands.
DENIED_FUNCTIONS: frozenset[str] = frozenset({
    "sleep", "pg_sleep", "benchmark", "load_file", "xp_cmdshell", "openrowset",
    "pg_read_file", "pg_ls_dir", "lo_import", "lo_export",
    "readfile", "writefile", "get_settings", "current_setting", "shutdown",
})

# Resolves (schema, table) → column names, or None when the table is unknown.
TableResolver = Callable[[str, str], "set[str] | None"]


@dataclass
class GuardResult:
    """Outcome of static validation; ``sql`` may be rewritten (LIMIT enforced)."""

    ok: bool
    sql: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tables: list[tuple[str, str]] = field(default_factory=list)  # (schema, table)


class SQLGuard:
    """Static validator for read-only SELECT statements."""

    def __init__(
        self,
        default_limit: int = 500,
        table_resolver: TableResolver | None = None,
    ) -> None:
        self.default_limit = int(default_limit)
        self.table_resolver = table_resolver

    def validate(self, sql: str, dialect: str = "") -> GuardResult:
        if not sql or not sql.strip():
            return GuardResult(ok=False, sql=sql, errors=["empty SQL"])

        # Rule 1: exactly one parseable statement.
        try:
            statements = sqlglot.parse(sql, read=dialect or None)
        except Exception as e:  # noqa: BLE001 - parse errors are user-facing
            return GuardResult(ok=False, sql=sql, errors=[f"parse error: {e}"])
        statements = [s for s in statements if s is not None]
        if len(statements) != 1:
            return GuardResult(
                ok=False,
                sql=sql,
                errors=[f"expected exactly one statement, got {len(statements)}"],
            )
        stmt = statements[0]

        # Rule 2: read-only root node.
        if not isinstance(stmt, (exp.Select, exp.Union)):
            kind = type(stmt).__name__
            return GuardResult(
                ok=False,
                sql=sql,
                errors=[f"only SELECT statements are allowed (got {kind})"],
            )

        # Rule 3: deny-listed functions.
        errors: list[str] = []
        for node in stmt.find_all(exp.Func):
            name = _function_name(node)
            if name in DENIED_FUNCTIONS:
                errors.append(f"function '{name}' is not allowed")

        # Rule 4: SELECT … INTO creates tables on some engines.
        if stmt.find(exp.Into):
            errors.append("SELECT ... INTO is not allowed")

        # Rule 5: table/column existence against the catalog.
        tables, warnings = self._check_tables_and_columns(stmt)
        errors.extend(w[6:] for w in warnings if w.startswith("ERROR:"))

        if errors:
            return GuardResult(ok=False, sql=sql, errors=errors, tables=tables)

        # Rule 6: LIMIT enforcement (rewrites the SQL when needed).
        rewritten, limit_warnings = _enforce_limit(stmt, self.default_limit, dialect)

        return GuardResult(
            ok=True,
            sql=rewritten,
            warnings=[w for w in warnings if not w.startswith("ERROR:")] + limit_warnings,
            tables=tables,
        )

    # ── Helpers ────────────────────────────────────────────────────────

    def _check_tables_and_columns(
        self, stmt: exp.Expression
    ) -> tuple[list[tuple[str, str]], list[str]]:
        if self.table_resolver is None:
            return [], []
        cte_names = {cte.alias_or_name for cte in stmt.find_all(exp.CTE)}
        referenced: list[tuple[str, str]] = []
        known_columns: set[str] = set()
        warnings: list[str] = []
        for table in stmt.find_all(exp.Table):
            name = table.name
            if not name or name in cte_names:
                # CTE names surface as Table nodes too; they are not physical.
                continue
            schema = table.db or ""
            referenced.append((schema, name))
            columns = self.table_resolver(schema, name)
            if columns is None:
                warnings.append(f"ERROR:table '{schema + '.' if schema else ''}{name}' not found")
            else:
                known_columns.update(columns)
        # Column existence is advisory: subquery aliases legitimately shadow
        # physical columns, so a miss produces a warning, never an error.
        if known_columns:
            aliased = {a.alias_or_name for a in stmt.find_all(exp.Alias)}
            for column in stmt.find_all(exp.Column):
                if (
                    column.name
                    and column.name not in known_columns
                    and column.name not in aliased
                ):
                    warnings.append(
                        f"column '{column.name}' not found in catalog (may be an alias)"
                    )
        return referenced, warnings


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    try:
        return node.sql_name().lower()
    except Exception:
        return ""


def _enforce_limit(
    stmt: exp.Expression, default_limit: int, dialect: str
) -> tuple[str, list[str]]:
    """Guarantee an outer LIMIT <= default_limit, rewriting the SQL if needed."""
    warnings: list[str] = []
    limit = stmt.find(exp.Limit)
    if limit is not None and limit.parent is stmt:
        try:
            requested = int(limit.expression.to_py())
        except Exception:
            requested = None
        if requested is not None and requested > default_limit:
            limit.set("expression", exp.Literal.number(default_limit))
            warnings.append(f"LIMIT {requested} reduced to {default_limit}")
        return stmt.sql(dialect=dialect or None), warnings
    inner = stmt.sql(dialect=dialect or None)
    wrapped = f"SELECT * FROM ({inner}) AS _dawu_limited LIMIT {default_limit}"
    return wrapped, warnings + [f"LIMIT {default_limit} auto-applied"]
