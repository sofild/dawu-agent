"""Tests for configuration management."""

import os

import pytest

import dawu_agent.config.loader as loader_module
from dawu_agent.config.loader import ConfigLoader, PermissionsSettings


class TestConfigLoader:
    def test_load_default_settings(self, monkeypatch):
        """Test loading settings with defaults (isolated from a local .env)."""
        # A developer .env pointed at a real model must not change what
        # "defaults" means: skip dotenv and clear model-related env vars.
        monkeypatch.setattr(loader_module, "load_dotenv", lambda *a, **k: None)
        for key in list(os.environ):
            if key.startswith(("MODEL_", "FALLBACK_", "LLM_")):
                monkeypatch.delenv(key, raising=False)
        loader = ConfigLoader()
        settings = loader.load(env="development")

        assert settings.env == "development"
        assert settings.llm.provider == "anthropic"
        assert settings.llm.model == "claude-3-5-sonnet-20241022"
        assert settings.agent.max_turns == 100
        # Permissions section from YAML is now a real settings object.
        assert settings.permissions.default_mode == "default"
        assert settings.permissions.rules["settings"][0]["pattern"] == "file_write"

    def test_settings_validation(self):
        """Test pydantic validation catches invalid values."""
        with pytest.raises(ValueError):
            PermissionsSettings(default_mode="not-a-mode")

    def test_unknown_permission_mode_fails_fast(self):
        """`default_mode` must be a known PermissionMode; typos are not ignored."""
        with pytest.raises(ValueError):
            PermissionsSettings(default_mode="yolo")

    def test_all_permission_modes_accepted(self):
        from dawu_agent.security.permissions import PermissionMode

        for mode in PermissionMode:
            assert PermissionsSettings(default_mode=mode.value).default_mode == mode.value

    def test_env_interpolation_unset_becomes_empty(self):
        """An unset ${VAR} yields '' so presence checks (e.g. api_key) work."""
        loader = ConfigLoader()
        assert loader._interpolate_env_vars("${DAWU_DEFINITELY_UNSET_VAR}") == ""
        assert loader._interpolate_env_vars("${DAWU_DEFINITELY_UNSET_VAR:-fallback}") == "fallback"


class TestToolsConfig:
    """Regression: the YAML `tools:` block used to be silently dropped."""

    def test_tools_section_reaches_settings(self):
        settings = ConfigLoader().load(env="development")
        assert settings.tools.max_concurrent_tools == 5
        assert settings.tools.mcp_connect_timeout_seconds == 10.0
        assert [s["name"] for s in settings.tools.mcp_servers] == ["filesystem", "sqlite"]
        # Sample servers in the repo have no binaries and must be off by default.
        assert all(s.get("enabled") is False for s in settings.tools.mcp_servers)

    def test_defaults_without_yaml(self):
        from dawu_agent.config.loader import ToolsConfig

        tools = ToolsConfig()
        assert tools.max_concurrent_tools == 5
        assert tools.mcp_servers == []

    @pytest.fixture
    def agent(self):
        from dawu_agent.config.loader import Settings
        from dawu_agent.core.agent import Agent
        from dawu_agent.observability.telemetry import TelemetryManager

        telemetry = TelemetryManager(Settings())
        telemetry.initialize()
        return Agent(settings=Settings(), telemetry=telemetry)

    def test_registry_uses_configured_concurrency(self):
        from dawu_agent.config.loader import Settings, ToolsConfig
        from dawu_agent.core.agent import Agent
        from dawu_agent.observability.telemetry import TelemetryManager

        settings = Settings(tools=ToolsConfig(max_concurrent_tools=3))
        agent = Agent(settings=settings, telemetry=TelemetryManager(settings))
        assert agent._tool_registry._max_concurrent == 3

    def test_connect_skips_disabled_and_isolates_failures(self, agent, monkeypatch):
        import asyncio

        from dawu_agent.core import agent as agent_module
        from dawu_agent.tools.base import Tool, ToolResult

        class FakeAdapter:
            instances: list["FakeAdapter"] = []

            def __init__(self, cfg):
                self.cfg = cfg
                self.disconnected = False
                FakeAdapter.instances.append(self)

            async def connect(self):
                if self.cfg["name"] == "broken":
                    raise RuntimeError("boom")
                if self.cfg["name"] == "slow":
                    await asyncio.sleep(10)

            async def disconnect(self):
                self.disconnected = True

            def wrap_tools(self):
                return [_Echo("mcp_echo")]

        class _Echo(Tool):
            def __init__(self, name):
                self._name = name

            @property
            def name(self):
                return self._name

            @property
            def description(self):
                return ""

            @property
            def input_schema(self):
                return {"type": "object", "properties": {}}

            async def execute(self, arguments):
                return ToolResult.ok("ok")

        FakeAdapter.instances = []
        monkeypatch.setattr(agent_module, "MCPAdapter", FakeAdapter)
        agent.settings.tools.mcp_servers = [
            {"name": "off", "enabled": False},
            {"name": "broken"},
            {"name": "slow"},
            {"name": "good"},
        ]
        agent.settings.tools.mcp_connect_timeout_seconds = 0.05

        asyncio.run(agent._connect_mcp_servers())

        touched = [a.cfg["name"] for a in FakeAdapter.instances]
        assert touched == ["broken", "slow", "good"]  # disabled is never constructed
        assert [a.cfg["name"] for a in agent._mcp_adapters] == ["good"]
        assert agent._tool_registry.get("mcp_echo") is not None
        # Failed and timed-out handshakes release whatever they opened.
        assert all(a.disconnected for a in FakeAdapter.instances if a.cfg["name"] != "good")

        asyncio.run(agent._disconnect_mcp_servers())
        assert agent._mcp_adapters == []
        assert all(a.disconnected for a in FakeAdapter.instances)
