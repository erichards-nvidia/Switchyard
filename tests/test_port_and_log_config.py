"""Unit tests for port resolution, log path generation, and secrets.json integration.

Covers the changes that:
1. Moved server logs from /tmp/ to repo-local tmp/logs/ with username scoping.
2. Made port configurable via secrets.json (``server.port``).
3. Added ``resolve_port()`` helper used by all CLI entry points.
4. Added ``_log_path()`` helpers in run_routellm_server and run_proxy_benchmark.
5. Extended ``get_api_config()`` in run_routellm_server to return port.
"""

import json
import getpass
from pathlib import Path
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# resolve_port (nemo_switchyard.server.nemo_switchyard_server_config)
# ---------------------------------------------------------------------------


class TestResolvePort:
    """Tests for the shared ``resolve_port()`` helper."""

    def test_returns_port_from_secrets(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"server": {"port": 5555}}))

        from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port
        assert resolve_port(secrets_file=secrets) == 5555

    def test_returns_default_when_no_server_section(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"nvidia": {"api_key": "k"}}))

        from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=secrets) == DEFAULT_PORT

    def test_returns_default_when_file_missing(self, tmp_path):
        from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=tmp_path / "nonexistent.json") == DEFAULT_PORT

    def test_returns_default_on_malformed_json(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text("NOT JSON")

        from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=secrets) == DEFAULT_PORT

    def test_returns_default_when_port_missing_from_server(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"server": {}}))

        from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=secrets) == DEFAULT_PORT

    def test_coerces_string_port_to_int(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"server": {"port": "8080"}}))

        from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port
        assert resolve_port(secrets_file=secrets) == 8080

    def test_returns_default_when_server_is_not_dict(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({"server": "not-a-dict"}))

        from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port, DEFAULT_PORT
        assert resolve_port(secrets_file=secrets) == DEFAULT_PORT


# ---------------------------------------------------------------------------
# NemoSwitchyardServerConfig defaults
# ---------------------------------------------------------------------------


class TestServerConfigDefaults:
    """Verify the dataclass uses DEFAULT_PORT."""

    def test_default_port(self):
        from nemo_switchyard.server.nemo_switchyard_server_config import (
            NemoSwitchyardServerConfig,
            DEFAULT_PORT,
        )
        config = NemoSwitchyardServerConfig()
        assert config.port == DEFAULT_PORT
        assert config.port == 4000

    def test_custom_port(self):
        from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig
        config = NemoSwitchyardServerConfig(port=9999)
        assert config.port == 9999


# ---------------------------------------------------------------------------
# _log_path (run_routellm_server)
# ---------------------------------------------------------------------------


class TestLogPathRouteLLM:
    """Tests for the ``_log_path()`` helper in ``run_routellm_server``."""

    def test_path_is_inside_repo_tmp_logs(self):
        from run_routellm_server import _log_path, LOG_DIR
        path = _log_path("routellm_server", 4000)
        assert path.parent == LOG_DIR

    def test_filename_contains_prefix_port_username(self):
        from run_routellm_server import _log_path
        path = _log_path("routellm_server", 4000)
        username = getpass.getuser()
        assert path.name == f"routellm_server_4000_{username}.log"

    def test_different_ports_different_files(self):
        from run_routellm_server import _log_path
        p1 = _log_path("routellm_server", 4000)
        p2 = _log_path("routellm_server", 5000)
        assert p1 != p2

    def test_different_prefixes_different_files(self):
        from run_routellm_server import _log_path
        p1 = _log_path("routellm_server", 4000)
        p2 = _log_path("proxy", 4000)
        assert p1 != p2

    def test_creates_log_dir(self, tmp_path):
        """_log_path should create the directory if it doesn't exist."""
        log_dir = tmp_path / "logs"
        assert not log_dir.exists()

        with patch("run_routellm_server.LOG_DIR", log_dir):
            from run_routellm_server import _log_path
            path = _log_path("test", 4000)
            assert log_dir.exists()
            assert path.parent == log_dir


# ---------------------------------------------------------------------------
# _log_path (run_proxy_benchmark)
# ---------------------------------------------------------------------------


class TestLogPathBenchmark:
    """Tests for the ``_log_path()`` helper in ``run_proxy_benchmark``."""

    def test_path_is_inside_repo_tmp_logs(self):
        from run_proxy_benchmark import _log_path, LOG_DIR
        path = _log_path("proxy", 4000)
        assert path.parent == LOG_DIR

    def test_filename_contains_prefix_port_username(self):
        from run_proxy_benchmark import _log_path
        path = _log_path("proxy", 4000)
        username = getpass.getuser()
        assert path.name == f"proxy_4000_{username}.log"

    def test_creates_log_dir(self, tmp_path):
        log_dir = tmp_path / "logs"
        assert not log_dir.exists()

        with patch("run_proxy_benchmark.LOG_DIR", log_dir):
            from run_proxy_benchmark import _log_path
            path = _log_path("test", 4000)
            assert log_dir.exists()
            assert path.parent == log_dir


# ---------------------------------------------------------------------------
# get_api_config (run_routellm_server) — port field
# ---------------------------------------------------------------------------


class TestGetApiConfigPort:
    """Tests for ``get_api_config()`` returning ``port`` from secrets."""

    def test_returns_port_from_secrets(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({
            "server": {"port": 7777},
            "nvidia": {"api_key": "k", "base_url": "http://x"},
        }))

        from run_routellm_server import get_api_config
        with patch("run_routellm_server.SECRETS_FILE", secrets), \
             patch.dict("os.environ", {}, clear=True):
            config = get_api_config()
        assert config["port"] == 7777

    def test_returns_none_when_no_server_section(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({
            "nvidia": {"api_key": "k", "base_url": "http://x"},
        }))

        from run_routellm_server import get_api_config
        with patch("run_routellm_server.SECRETS_FILE", secrets), \
             patch.dict("os.environ", {}, clear=True):
            config = get_api_config()
        assert config["port"] is None

    def test_returns_none_when_no_secrets_file(self, tmp_path):
        from run_routellm_server import get_api_config
        with patch("run_routellm_server.SECRETS_FILE", tmp_path / "missing.json"), \
             patch.dict("os.environ", {}, clear=True):
            config = get_api_config()
        assert config["port"] is None

    def test_still_returns_api_key_and_base(self, tmp_path):
        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({
            "server": {"port": 5000},
            "nvidia": {"api_key": "my-key", "base_url": "http://nvidia"},
        }))

        from run_routellm_server import get_api_config
        with patch("run_routellm_server.SECRETS_FILE", secrets), \
             patch.dict("os.environ", {}, clear=True):
            config = get_api_config()
        assert config["api_key"] == "my-key"
        assert config["api_base"] == "http://nvidia"
        assert config["port"] == 5000


# ---------------------------------------------------------------------------
# Multi-user safety
# ---------------------------------------------------------------------------


class TestMultiUserSafety:
    """Verify that different usernames produce different log paths."""

    def test_different_users_get_different_log_files(self):
        import run_routellm_server
        from run_routellm_server import _log_path

        with patch.object(run_routellm_server.getpass, "getuser", return_value="alice"):
            path_alice = _log_path("routellm_server", 4000)
        with patch.object(run_routellm_server.getpass, "getuser", return_value="bob"):
            path_bob = _log_path("routellm_server", 4000)

        assert path_alice != path_bob
        assert "alice" in path_alice.name
        assert "bob" in path_bob.name
        assert path_alice.parent == path_bob.parent == run_routellm_server.LOG_DIR

    def test_same_user_same_port_same_file(self):
        import run_routellm_server
        from run_routellm_server import _log_path

        with patch.object(run_routellm_server.getpass, "getuser", return_value="alice"):
            p1 = _log_path("routellm_server", 4000)
            p2 = _log_path("routellm_server", 4000)

        assert p1 == p2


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


# ---------------------------------------------------------------------------
# RouterServer._log_path attribute
# ---------------------------------------------------------------------------


class TestRouterServerLogPath:
    """Verify RouterServer stores and uses the log path correctly."""

    def test_init_has_log_path_none(self):
        from run_routellm_server import RouterServer
        server = RouterServer(port=4000)
        assert server._log_path is None

    def test_show_log_returns_early_when_no_log_path(self, capsys):
        from run_routellm_server import RouterServer
        server = RouterServer(port=4000)
        server._show_log()
        captured = capsys.readouterr()
        assert captured.out == ""
