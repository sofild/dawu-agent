"""Table-level access policy (P4): ``scope: data`` permission rules pushed down
into SQL validation.

A permission rule ``{scope: data, pattern: "run_readonly_sql|data_plan_and_execute",
action: deny, target: "hr_db.salary*"}`` matches tool calls by name and by the
data they touch. Tool-input matching alone cannot see the tables inside an SQL
string, so :class:`TablePolicy` carries the denied targets into the executor,
where the guard has already extracted every referenced table.
"""

from __future__ import annotations

from fnmatch import fnmatch
from typing import Any

from dawu_agent.security.permissions import Action, PermissionRule


class TablePolicy:
    """Denied ``source`` / ``source.table`` globs for data tools."""

    def __init__(self, denied_targets: list[str] | None = None) -> None:
        self.denied_targets = [t for t in (denied_targets or []) if t]

    @classmethod
    def from_rules(cls, rules: list[PermissionRule]) -> TablePolicy:
        return cls(
            [
                r.target
                for r in rules
                if r.scope == "data" and r.action == Action.DENY and r.target
            ]
        )

    def denies(self, source: str, table: str) -> bool:
        candidates = (source, f"{source}.{table}")
        return any(fnmatch(c, t) for t in self.denied_targets for c in candidates)

    def to_dict(self) -> dict[str, Any]:
        return {"denied_targets": list(self.denied_targets)}
