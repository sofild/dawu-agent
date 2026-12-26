"""Tests for security system."""

import pytest

from dawu_agent.security.permissions import Action, PermissionManager, PermissionMode
from dawu_agent.security.sandbox import SandboxManager


class TestPermissionManager:
    def test_hardcoded_deny(self):
        pm = PermissionManager()
        decision = pm.check_permission("bash", {"command": "sudo rm -rf /"})
        assert decision.action.value == "deny"
        assert "Hardcoded" in decision.reason

    def test_default_mode_allows_reads(self):
        pm = PermissionManager(PermissionMode.DEFAULT)
        decision = pm.check_permission("file_read", {"path": "./test.txt"})
        assert decision.action.value == "allow"

    def test_default_mode_asks_writes(self):
        pm = PermissionManager(PermissionMode.DEFAULT)
        decision = pm.check_permission("file_write", {"path": "./test.txt"})
        assert decision.action.value == "ask"

    def test_plan_mode_denies_writes(self):
        pm = PermissionManager(PermissionMode.PLAN)
        decision = pm.check_permission("file_write", {"path": "./test.txt"})
        assert decision.action.value == "deny"

    def test_user_rule_override(self):
        pm = PermissionManager()
        pm.add_rule("file_write", Action.ALLOW, 1, "tool")
        decision = pm.check_permission("file_write", {"path": "./test.txt"})
        assert decision.action.value == "allow"

    def test_deny_overrides_allow(self):
        pm = PermissionManager()
        # Hardcoded deny for config files should override user allow
        decision = pm.check_permission("file_write", {"path": "config/settings.yaml"})
        assert decision.action.value == "deny"

    # ── Regression: path / process scoped rules must actually match ──────

    @pytest.mark.parametrize(
        "path",
        [
            "config/settings.yaml",
            "./config/settings.yaml",
            "config\\settings.yaml",
            "/srv/app/config/settings.yaml",
            ".env",
            ".env.local",
            "secrets/server.pem",
            "secrets/server.key",
        ],
    )
    def test_hardcoded_path_denies_fire(self, path):
        pm = PermissionManager()
        decision = pm.check_permission("file_write", {"path": path})
        assert decision.action == Action.DENY
        assert decision.matched_rule is not None
        assert decision.matched_rule.level == 0

    @pytest.mark.parametrize("path", ["config_notes.txt", "src/config.py", "environment.md"])
    def test_hardcoded_path_denies_are_precise(self, path):
        # Similar-looking names must not be caught by the globs.
        pm = PermissionManager()
        decision = pm.check_permission("file_write", {"path": path})
        assert decision.action == Action.ASK  # default mode: write asks

    @pytest.mark.parametrize(
        "command",
        ["sudo rm -rf /", "sudo apt install x", "ls && sudo rm x", "echo hi; chmod 777 /etc"],
    )
    def test_hardcoded_process_denies_fire(self, command):
        pm = PermissionManager()
        decision = pm.check_permission("bash", {"command": command})
        assert decision.action == Action.DENY

    def test_hardcoded_denies_survive_bypass_mode(self):
        pm = PermissionManager(PermissionMode.BYPASS_PERMISSIONS)
        assert pm.check_permission("file_write", {"path": "notes.txt"}).action == Action.ALLOW
        assert pm.check_permission("file_write", {"path": "config/x.yaml"}).action == Action.DENY
        assert pm.check_permission("bash", {"command": "sudo x"}).action == Action.DENY

    def test_user_deny_outranks_user_allow_regardless_of_load_order(self):
        pm = PermissionManager()
        pm.add_rule("file_write", Action.ALLOW, 3, "tool")
        pm.add_rule("file_write", Action.DENY, 1, "tool", target="*.env")
        assert pm.check_permission("file_write", {"path": "a.env"}).action == Action.DENY
        assert pm.check_permission("file_write", {"path": "a.txt"}).action == Action.ALLOW

    def test_tool_rule_with_target_requires_path_match(self):
        pm = PermissionManager()
        pm.add_rule("file_write", Action.ASK, 2, "tool", target="*.py")
        assert pm.check_permission("file_write", {"path": "a.py"}).action == Action.ASK
        # data_query has no path → a path-constrained rule cannot match it
        assert pm.check_permission("data_query", {"sql": "select 1"}).action == Action.ALLOW

    def test_ask_mode_asks_for_every_tool(self):
        pm = PermissionManager(PermissionMode.ASK)
        assert pm.check_permission("file_read", {"path": "x"}).action == Action.ASK
        assert pm.check_permission("data_query", {"sql": "select 1"}).action == Action.ASK

    def test_add_rule_rejects_level_zero(self):
        pm = PermissionManager()
        with pytest.raises(ValueError):
            pm.add_rule("file_write", Action.DENY, 0, "tool")


class TestSandboxManager:
    def test_validate_path_allows_whitelist(self):
        sm = SandboxManager(allowed_paths=["./workspace"])
        decision = sm.validate_path("./workspace/test.txt")
        assert decision.allowed

    def test_validate_path_denies_outside(self):
        sm = SandboxManager(allowed_paths=["./workspace"])
        decision = sm.validate_path("/etc/passwd")
        assert not decision.allowed

    def test_validate_command_detects_dangerous(self):
        sm = SandboxManager()
        decision = sm.validate_command("sudo rm -rf /")
        assert not decision.allowed
        assert decision.risk_score == 1.0

    def test_validate_command_allows_safe(self):
        sm = SandboxManager()
        decision = sm.validate_command("ls -la")
        assert decision.allowed
        assert decision.risk_score < 0.5
