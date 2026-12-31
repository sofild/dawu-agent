"""Permission model with modes and a 7-level rule hierarchy.

Rule levels (lower = higher priority):
    0. Hardcoded deny   — immutable, not overridable by any mode or user rule
    1. Settings deny    — user rules from config (``rules.settings``)
    2. Settings ask
    3. Settings allow
    4. Hook deny        — reserved
    5. Auto-approve     — mode-based (accept_edits / accept_all)
    6. Default fallback — read allowed, write/execute ask

The first matching rule wins.  User rules with the same action are added at the
level that matches their action (see :meth:`PermissionManager.add_rule`), so a
user ``allow`` can never shadow a user ``deny``.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class PermissionMode(Enum):
    """Permission modes.

    - ``default``            : read-only tools allowed, write/execute tools ask.
    - ``accept_edits``       : file write tools allowed, everything else as default.
    - ``plan``               : only read-only tools allowed, everything else denied.
    - ``ask``                : every tool call requires user confirmation.
    - ``accept_all``         : everything allowed after user rules are evaluated.
    - ``bypass_permissions`` : everything allowed except hardcoded denies.
    """

    DEFAULT = "default"
    ACCEPT_EDITS = "accept_edits"
    BYPASS_PERMISSIONS = "bypass_permissions"
    PLAN = "plan"
    ACCEPT_ALL = "accept_all"
    ASK = "ask"


class Action(Enum):
    """Permission actions."""

    DENY = "deny"
    ALLOW = "allow"
    ASK = "ask"


READ_ONLY_TOOLS: frozenset[str] = frozenset({
    "file_read", "file_list", "data_query",
    # Database access tools: read-only by construction (guarded SELECT only).
    "list_sources", "describe_table", "run_readonly_sql", "search_catalog",
    "profile_column", "data_check_availability", "data_plan_and_execute",
    "search_knowledge", "lookup_metric", "cross_source_query", "run_query_recipe",
})
WRITE_TOOLS: frozenset[str] = frozenset({
    "file_write", "file_edit", "save_verified_query", "save_query_recipe",
})
EXECUTE_TOOLS: frozenset[str] = frozenset({"bash", "python_execute"})
# Data-admin actions: they change runtime state (registering a source) or scan
# a whole database (survey), so they ask even though they are not writes.
DATA_ADMIN_TOOLS: frozenset[str] = frozenset({"db_connect", "survey_datasource"})

# Level assigned to a user rule for each action.  Deny always outranks ask,
# which outranks allow, regardless of the order rules are loaded in.
_ACTION_LEVELS: dict[Action, int] = {
    Action.DENY: 1,
    Action.ASK: 2,
    Action.ALLOW: 3,
}

_SHELL_SEPARATORS = re.compile(r"\|\||&&|[;|\n]")


def _normalize_path(path: str) -> str:
    """Normalize separators and a leading ``./`` so globs match on any OS."""
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _path_matches(path: str, glob: str) -> bool:
    """Match a path against a glob, also trying trailing directory suffixes.

    ``config/*`` should deny ``/srv/app/config/x.yaml`` as well as the relative
    ``config/x.yaml``; a deny that only fires on relative paths is no deny.
    """
    normalized = _normalize_path(path)
    glob_normalized = glob.replace("\\", "/")
    if fnmatch.fnmatch(normalized, glob_normalized):
        return True
    parts = normalized.split("/")
    return any(
        fnmatch.fnmatch("/".join(parts[i:]), glob_normalized)
        for i in range(1, len(parts))
    )


def tables_in_sql(sql: str) -> list[str]:
    """Best-effort table names after FROM/JOIN (enough for permission matching)."""
    return [
        match.rsplit(".", 1)[-1]
        for match in re.findall(r"\b(?:from|join)\s+([A-Za-z_][\w.]*)", sql or "", re.IGNORECASE)
    ]


@dataclass
class PermissionRule:
    """Single permission rule.

    Semantics by ``scope``:

    - ``tool``    : ``pattern`` is a tool-name glob.  If ``target`` is set it is
                    an optional path glob the call's ``path`` must also match.
    - ``path``    : ``target`` (or ``pattern`` when ``target`` is None) is the
                    path glob; when ``target`` is set, ``pattern`` must also
                    match the tool name.
    - ``process`` : ``pattern`` is matched as a glob/prefix against each shell
                    segment of the call's ``command`` (``sudo*``, ``rm -rf /``).
    - ``network`` : ``pattern`` is matched against the call's ``url``.
    - ``data``    : ``pattern`` is a tool-name glob and ``target`` a
                    ``source`` or ``source.table`` glob (``hr_db``,
                    ``hr_db.salary*``). The call matches when its ``source``
                    (or ``source.table`` for the tables named in its ``sql`` /
                    ``table`` arguments) hits the target. DENY rules are also
                    pushed into SQL validation (see ``data/access.py``), so a
                    table hidden by an alias or a subquery stays denied.
    """

    pattern: str
    action: Action
    level: int  # 0-6, lower = higher priority
    scope: str  # tool | path | network | process | data
    target: str | None = None  # e.g. file glob pattern

    def matches(self, tool_name: str, params: dict[str, Any]) -> bool:
        """Check if this rule matches the tool call."""
        if self.scope == "tool":
            if not fnmatch.fnmatch(tool_name, self.pattern):
                return False
            if self.target is None:
                return True
            path = params.get("path")
            return path is not None and _path_matches(str(path), self.target)

        if self.scope == "data":
            if self.target is None:
                return False
            # ``pattern`` is a tool-name glob; "|" separates alternatives.
            if not any(fnmatch.fnmatch(tool_name, p) for p in self.pattern.split("|")):
                return False
            source = str(params.get("source") or "")
            tables = tables_in_sql(str(params.get("sql") or ""))
            if params.get("table"):
                tables.append(str(params["table"]))
            candidates = {source, *(f"{source}.{table}" for table in tables if source)}
            return any(fnmatch.fnmatch(c, self.target) for c in candidates)

        if self.scope == "path":
            path = params.get("path")
            if path is None:
                return False
            if self.target is not None:
                if not fnmatch.fnmatch(tool_name, self.pattern):
                    return False
                path_glob = self.target
            else:
                path_glob = self.pattern
            return _path_matches(str(path), path_glob)

        if self.scope == "process":
            command = params.get("command")
            if command is None:
                return False
            segments = _SHELL_SEPARATORS.split(str(command))
            return any(self._segment_matches(seg.strip()) for seg in segments)

        if self.scope == "network":
            url = params.get("url")
            return url is not None and fnmatch.fnmatch(str(url), self.pattern)

        return False

    def _segment_matches(self, segment: str) -> bool:
        if not segment:
            return False
        if fnmatch.fnmatch(segment, self.pattern):
            return True
        prefix = self.pattern.rstrip("*")
        return bool(prefix) and segment.startswith(prefix)

    @property
    def priority(self) -> int:
        return self.level


@dataclass
class PermissionDecision:
    """Result of permission check."""

    action: Action
    matched_rule: PermissionRule | None = None
    reason: str = ""
    decision_chain: list[dict[str, Any]] = field(default_factory=list)


class PermissionManager:
    """Manages the 7-level permission rule hierarchy (see module docstring)."""

    # Hardcoded denies - immutable.  Level 0 rules are checked before any
    # mode handling, so even bypass_permissions cannot override them.
    HARDCODED_DENIES = [
        PermissionRule("rm -rf /", Action.DENY, 0, "process"),
        PermissionRule("sudo*", Action.DENY, 0, "process"),
        PermissionRule("chmod 777*", Action.DENY, 0, "process"),
        PermissionRule("mkfs*", Action.DENY, 0, "process"),
        PermissionRule("dd*", Action.DENY, 0, "process"),
        PermissionRule("file_write", Action.DENY, 0, "path", target="config/*"),
        PermissionRule("file_write", Action.DENY, 0, "path", target=".env*"),
        PermissionRule("file_write", Action.DENY, 0, "path", target="*.pem"),
        PermissionRule("file_write", Action.DENY, 0, "path", target="*.key"),
    ]

    def __init__(self, default_mode: PermissionMode = PermissionMode.DEFAULT) -> None:
        self.default_mode = default_mode
        self._rules: list[PermissionRule] = list(self.HARDCODED_DENIES)

    def add_rule(
        self,
        pattern: str,
        action: Action,
        level: int | None = None,
        scope: str = "tool",
        target: str | None = None,
    ) -> None:
        """Add a user-defined rule.

        ``level`` is derived from ``action`` (deny=1, ask=2, allow=3) unless an
        explicit level in 1-3 is given, which keeps deny > ask > allow ordering.
        """
        if level is None:
            level = _ACTION_LEVELS[action]
        if level <= 0 or level >= 4:
            raise ValueError("User rules must be level 1-3")
        self._rules.append(PermissionRule(pattern, action, level, scope, target))
        self._rules.sort(key=lambda r: r.priority)

    def remove_rule(self, pattern: str) -> None:
        """Remove a user-defined rule."""
        self._rules = [
            r for r in self._rules
            if not (r.pattern == pattern and r.level >= 1)
        ]

    def check_permission(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        session_context: dict[str, Any] | None = None,
    ) -> PermissionDecision:
        """Check permission through the rule hierarchy, then mode fallback."""
        decision_chain: list[dict[str, Any]] = []

        # Level 0: hardcoded denies are absolute.
        for rule in self._rules:
            if rule.level == 0 and rule.matches(tool_name, tool_input):
                decision_chain.append(self._chain_entry(rule))
                return PermissionDecision(
                    action=Action.DENY,
                    matched_rule=rule,
                    reason=f"Hardcoded deny: {rule.pattern}",
                    decision_chain=decision_chain,
                )

        if self.default_mode == PermissionMode.BYPASS_PERMISSIONS:
            return PermissionDecision(action=Action.ALLOW, reason="bypass_permissions mode")

        if self.default_mode == PermissionMode.PLAN and tool_name not in READ_ONLY_TOOLS:
            return PermissionDecision(
                action=Action.DENY,
                reason="plan mode: write/execute operations denied",
            )

        # Levels 1-3: user rules, highest priority first.  The first match wins.
        for rule in self._rules:
            if rule.level == 0 or not rule.matches(tool_name, tool_input):
                continue
            decision_chain.append(self._chain_entry(rule))
            return PermissionDecision(
                action=rule.action,
                matched_rule=rule,
                reason=f"Rule (level {rule.level}): {rule.pattern}",
                decision_chain=decision_chain,
            )

        if self.default_mode == PermissionMode.ACCEPT_ALL:
            return PermissionDecision(
                action=Action.ALLOW,
                reason="accept_all mode",
                decision_chain=decision_chain,
            )

        if self.default_mode == PermissionMode.ASK:
            return PermissionDecision(
                action=Action.ASK,
                reason="ask mode: all tool calls require confirmation",
                decision_chain=decision_chain,
            )

        if self.default_mode == PermissionMode.ACCEPT_EDITS and tool_name in WRITE_TOOLS:
            return PermissionDecision(
                action=Action.ALLOW,
                reason="accept_edits mode",
                decision_chain=decision_chain,
            )

        # Level 6: default fallback — ask for write/execute/data-admin, allow reads.
        if (
            tool_name in WRITE_TOOLS
            or tool_name in EXECUTE_TOOLS
            or tool_name in DATA_ADMIN_TOOLS
        ):
            return PermissionDecision(
                action=Action.ASK,
                reason="default mode: write/execute requires confirmation",
                decision_chain=decision_chain,
            )

        return PermissionDecision(
            action=Action.ALLOW,
            reason="default mode: read operations allowed",
            decision_chain=decision_chain,
        )

    def get_effective_rules(self) -> list[PermissionRule]:
        """Return all effective rules."""
        return list(self._rules)

    @staticmethod
    def _chain_entry(rule: PermissionRule) -> dict[str, Any]:
        return {
            "level": rule.level,
            "pattern": rule.pattern,
            "action": rule.action.value,
            "scope": rule.scope,
        }
