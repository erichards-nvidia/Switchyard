"""Unit tests for port resolution and secrets.json integration.

Covers:
1. Made port configurable via secrets.json (``server.port``).
2. Added ``resolve_port()`` helper used by all CLI entry points.
"""

import json
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# resolve_port (nemo_switchyard.server.server_config)
# ---------------------------------------------------------------------------


class TestResolvePort:
    """Tests for the shared ``resolve_port()`` helper."""

    def test_returns_port_from_secrets(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"server": {"port": 5555}}))

        from nemo_switchyard.server.server_config import resolve_port
        assert resolve_port(secrets_file=secrets) == 5555

    def test_returns_default_when_no_server_section(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"nvidia": {"api_key": "k"}}))

        from nemo_switchyard.server.server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=secrets) == DEFAULT_PORT

    def test_returns_default_when_file_missing(self, tmp_path):
        from nemo_switchyard.server.server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=tmp_path / "nonexistent.json") == DEFAULT_PORT

    def test_returns_default_on_malformed_json(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text("NOT JSON")

        from nemo_switchyard.server.server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=secrets) == DEFAULT_PORT

    def test_returns_default_when_port_missing_from_server(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"server": {}}))

        from nemo_switchyard.server.server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=secrets) == DEFAULT_PORT

    def test_coerces_string_port_to_int(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"server": {"port": "8080"}}))

        from nemo_switchyard.server.server_config import resolve_port
        assert resolve_port(secrets_file=secrets) == 8080

    def test_returns_default_when_server_is_not_dict(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"server": "not-a-dict"}))

        from nemo_switchyard.server.server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=secrets) == DEFAULT_PORT


# ---------------------------------------------------------------------------
# NemoSwitchyardServerConfig defaults
# ---------------------------------------------------------------------------


class TestServerConfigDefaults:
    """Verify the dataclass uses DEFAULT_PORT."""

    def test_default_port(self):
        from nemo_switchyard.server.server_config import (
            NemoSwitchyardServerConfig,
            DEFAULT_PORT,
        )
        config = NemoSwitchyardServerConfig()
        assert config.port == DEFAULT_PORT
        assert config.port == 4000

    def test_custom_port(self):
        from nemo_switchyard.server.server_config import NemoSwitchyardServerConfig
        config = NemoSwitchyardServerConfig(port=9999)
        assert config.port == 9999


# ---------------------------------------------------------------------------
# secrets.template.json structure
# ---------------------------------------------------------------------------


class TestSecretsTemplate:
    """Verify the secrets template has the expected structure."""

    def test_template_has_server_port(self):
        template_path = Path(__file__).parent.parent / "secrets" / "secrets.template.json"
        with open(template_path) as f:
            template = json.load(f)

        assert "server" in template
        assert "port" in template["server"]
        assert isinstance(template["server"]["port"], int)

    def test_template_still_has_nvidia_section(self):
        template_path = Path(__file__).parent.parent / "secrets" / "secrets.template.json"
        with open(template_path) as f:
            template = json.load(f)

        assert "nvidia" in template
        assert "api_key" in template["nvidia"]
        assert "base_url" in template["nvidia"]
