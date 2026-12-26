"""Tests for configuration management."""

import pytest

from dawu_agent.config.loader import ConfigLoader, PermissionsSettings


class TestConfigLoader:
    def test_load_default_settings(self):
        """Test loading settings with defaults."""
        loader = ConfigLoader()
        settings = loader.load(env="development")

        assert settings.env == "development"
        assert settings.llm.provider == "anthropic"
        assert settings.llm.model == "claude-3-5-sonnet-20241022"
        assert settings.agent.max_turns == 50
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
