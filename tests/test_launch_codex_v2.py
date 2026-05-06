# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``switchyard.cli.launchers.codex_cli_launcher``.

Exercises the public ``launch_codex`` entry, the private model-rewrite
request processor, the codex provider override builder, and the
``codex`` binary lookup. Real uvicorn and ``subprocess.run`` are mocked
— these tests don't start a server or spawn a child process.

Mirrors :mod:`tests.test_launch_claude_v2`; shared launcher helpers cover
the proxy process and live stats footer, while harness-specific tests stay
split by child process.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from switchyard.cli.launchers.codex_cli_launcher import (
    _EXIT_BINARY_NOT_FOUND,
    _EXIT_SIGINT,
    _PROVIDER_ID,
    _find_codex_binary,
    _find_free_port,
    _ModelRewriteRequestProcessor,
    _provider_overrides,
    launch_codex,
    launch_codex_random_routing,
)
from switchyard.cli.launchers.launch_intake_config import LaunchIntakeConfig
from switchyard.lib.chat_request import (
    AnthropicChatRequest,
    OpenAIChatRequest,
    ResponsesChatRequest,
)
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    BackendTier,
    RandomRoutingConfig,
)
from switchyard.lib.processors.random_routing_request_processor import (
    RandomRoutingRequestProcessor,
)
from switchyard.lib.proxy_context import ProxyContext

# ---------------------------------------------------------------------------
# _ModelRewriteRequestProcessor
# ---------------------------------------------------------------------------


class TestModelRewriteRequestProcessor:
    """Processor must rewrite ``body['model']`` for every ChatRequest subclass.

    Codex itself only ever sends ``ResponsesChatRequest``, but the
    processor is type-agnostic, so we exercise all three subclasses for
    parity with the launch_claude tests.
    """

    async def test_rewrites_responses_request(self):
        proc = _ModelRewriteRequestProcessor("nvidia/moonshotai/kimi-k2.5")
        req = ResponsesChatRequest({
            "model": "gpt-5.3-codex",
            "input": "hi",
        })
        out = await proc.process(ProxyContext(), req)
        assert out is req
        assert req.body["model"] == "nvidia/moonshotai/kimi-k2.5"

    async def test_rewrites_openai_chat_request(self):
        proc = _ModelRewriteRequestProcessor("target-model")
        req = OpenAIChatRequest({"model": "gpt-4o", "messages": []})
        await proc.process(ProxyContext(), req)
        assert req.body["model"] == "target-model"

    async def test_rewrites_anthropic_request(self):
        proc = _ModelRewriteRequestProcessor("target-model")
        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        })
        await proc.process(ProxyContext(), req)
        assert req.body["model"] == "target-model"


# ---------------------------------------------------------------------------
# _find_codex_binary
# ---------------------------------------------------------------------------


class TestFindCodexBinary:
    def test_returns_path_hit_when_on_path(self):
        with patch("shutil.which", return_value="/usr/local/bin/codex"):
            assert _find_codex_binary() == "/usr/local/bin/codex"

    def test_falls_back_to_npm_global(self, tmp_path, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda _: None)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        codex = tmp_path / ".npm-global" / "bin" / "codex"
        codex.parent.mkdir(parents=True)
        codex.write_text("#!/bin/sh\necho codex\n")
        codex.chmod(0o755)
        assert _find_codex_binary() == str(codex)

    def test_falls_back_to_local_bin(self, tmp_path, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda _: None)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        codex = tmp_path / ".local" / "bin" / "codex"
        codex.parent.mkdir(parents=True)
        codex.write_text("#!/bin/sh\necho codex\n")
        codex.chmod(0o755)
        assert _find_codex_binary() == str(codex)

    def test_returns_none_when_nowhere(self, tmp_path, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda _: None)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        assert _find_codex_binary() is None


# ---------------------------------------------------------------------------
# _find_free_port
# ---------------------------------------------------------------------------


class TestFindFreePort:
    def test_returns_usable_port(self):
        port = _find_free_port()
        assert 1024 <= port <= 65535


# ---------------------------------------------------------------------------
# _provider_overrides
# ---------------------------------------------------------------------------


class TestProviderOverrides:
    """The codex ``-c`` argv pairs are the contract with codex's TOML
    parser — typos here silently route the user to the built-in OpenAI
    provider instead of our proxy.  These assertions pin the wire shape.
    """

    def test_emits_six_overrides(self):
        out = _provider_overrides(54321)
        # Six ``-c key=value`` pairs = 12 argv entries (alternating).
        assert len(out) == 12
        # Every even index is the literal ``-c`` flag.
        assert all(out[i] == "-c" for i in range(0, len(out), 2))

    def test_activates_switchyard_provider(self):
        out = _provider_overrides(54321)
        assert f'model_provider="{_PROVIDER_ID}"' in out

    def test_base_url_includes_port_and_v1(self):
        out = _provider_overrides(54321)
        expected = f'model_providers.{_PROVIDER_ID}.base_url="http://127.0.0.1:54321/v1"'
        assert expected in out

    def test_wire_api_is_responses(self):
        # Codex speaks /v1/responses; SwitchyardV2ResponsesEndpoint
        # is what the inbound side mounts.  ``chat`` would route codex
        # to /v1/chat/completions which the proxy also serves but
        # bypasses codex's Responses-specific request shape.
        out = _provider_overrides(54321)
        assert f'model_providers.{_PROVIDER_ID}.wire_api="responses"' in out

    def test_env_key_is_openai_api_key(self):
        # Has to match the env var that ``_supervise_codex`` sets.
        out = _provider_overrides(54321)
        assert f'model_providers.{_PROVIDER_ID}.env_key="OPENAI_API_KEY"' in out

    def test_disables_openai_oauth(self):
        # Without this, codex still attempts ChatGPT OAuth refresh
        # against the built-in openai provider's token store.  The
        # 401 chatter is harmless but spammy; opting out is cleaner.
        out = _provider_overrides(54321)
        assert (
            f"model_providers.{_PROVIDER_ID}.requires_openai_auth=false" in out
        )

    def test_intake_appends_http_headers(self):
        intake = LaunchIntakeConfig.from_resolved(
            base_url=None,
            workspace=None,
            api_key=None,
            app="codex",
            task="developer-session",
            session_id="sess-xyz",
            target="codex",
        )
        out = _provider_overrides(54321, intake=intake)
        http_overrides = [arg for arg in out if "http_headers" in arg]

        assert len(http_overrides) == 1
        value = http_overrides[0].split("=", 1)[1]
        assert '"x-switchyard-intake-enabled"="true"' in value
        assert '"x-switchyard-intake-app"="codex"' in value
        assert '"proxy_x_session_id"="sess-xyz"' in value

# ---------------------------------------------------------------------------
# launch_codex — integration (with mocked externals)
# ---------------------------------------------------------------------------


def _make_fake_server(started: bool = True) -> MagicMock:
    """uvicorn.Server stand-in that reports started immediately."""
    server = MagicMock()
    server.started = started
    server.should_exit = False
    return server


def _stub_spawn_proxy(server: MagicMock):
    """Return a function that mimics _spawn_proxy_thread's (server, thread) tuple."""
    def _inner(switchyard, port):
        thread = MagicMock()
        return server, thread
    return _inner


@pytest.fixture(autouse=True)
def _mock_ready_and_tty(monkeypatch):
    """Launcher tests use fake servers, so bypass real HTTP readiness checks."""
    monkeypatch.setattr(
        "switchyard.cli.launchers.codex_cli_launcher._wait_ready",
        lambda port, timeout_s=10.0: True,
    )
    monkeypatch.setattr(
        "switchyard.cli.launchers.codex_cli_launcher.stdin_is_tty",
        lambda: False,
    )


class TestLaunchCodex:
    def test_happy_path(self, monkeypatch):
        fake_server = _make_fake_server(started=True)

        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_codex_binary",
            lambda: "/fake/bin/codex",
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_free_port",
            lambda: 54321,
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._spawn_proxy_thread",
            _stub_spawn_proxy(fake_server),
        )

        captured: dict = {}

        def fake_run(cmd, env, check):
            captured["cmd"] = cmd
            captured["env"] = env
            return subprocess.CompletedProcess(cmd, returncode=0)

        monkeypatch.setattr(subprocess, "run", fake_run)

        exit_code = launch_codex(
            model="nvidia/moonshotai/kimi-k2.5",
            base_url="https://inference-api.nvidia.com/v1",
            api_key="test-key",
            port=None,
            timeout=None,
            codex_args=["exec", "say hi"],
        )

        assert exit_code == 0
        cmd = captured["cmd"]
        # argv layout: [codex_bin, *six -c overrides (12 entries), -m, model, *codex_args]
        assert cmd[0] == "/fake/bin/codex"
        assert cmd[-4:] == ["-m", "nvidia/moonshotai/kimi-k2.5", "exec", "say hi"]
        # Provider overrides occupy indices 1..13 (12 entries).
        assert cmd[1] == "-c"
        assert any(
            v == 'model_provider="switchyard"' for v in cmd[1:13]
        )
        assert any(
            'base_url="http://127.0.0.1:54321/v1"' in v for v in cmd[1:13]
        )
        # OPENAI_API_KEY must be set (codex's provider config refuses to
        # start without it). Real upstream key is injected by the proxy
        # at call time — this is just a placeholder.
        assert captured["env"]["OPENAI_API_KEY"] == "switchyard"
        # Proxy torn down on return
        assert fake_server.should_exit is True

    def test_port_override(self, monkeypatch):
        fake_server = _make_fake_server(started=True)

        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_codex_binary",
            lambda: "/fake/bin/codex",
        )

        # If --port is set, _find_free_port should NOT be called
        def _should_not_be_called():
            raise AssertionError("_find_free_port called despite --port override")
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_free_port",
            _should_not_be_called,
        )

        captured: dict = {}

        def stub_spawn(switchyard, port):
            captured["port"] = port
            thread = MagicMock()
            return fake_server, thread

        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._spawn_proxy_thread",
            stub_spawn,
        )

        def fake_run(cmd, env, check):
            captured["cmd"] = cmd
            return subprocess.CompletedProcess(cmd, returncode=0)
        monkeypatch.setattr(subprocess, "run", fake_run)

        exit_code = launch_codex(
            model="m", base_url="u", api_key="k",
            port=4000, timeout=None, codex_args=[],
        )

        assert exit_code == 0
        assert captured["port"] == 4000
        # Provider override base_url must reflect the chosen port.
        assert any(
            'base_url="http://127.0.0.1:4000/v1"' in v for v in captured["cmd"]
        )

    def test_missing_binary_returns_127(self, monkeypatch):
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_codex_binary",
            lambda: None,
        )

        # If we reach _spawn_proxy_thread, we failed to short-circuit
        def _should_not_spawn(*args, **kwargs):
            raise AssertionError("proxy spawned despite missing binary")
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._spawn_proxy_thread",
            _should_not_spawn,
        )

        exit_code = launch_codex(
            model="m", base_url="u", api_key="k",
            port=None, timeout=None, codex_args=[],
        )
        assert exit_code == _EXIT_BINARY_NOT_FOUND

    def test_ctrl_c_returns_130_and_tears_down(self, monkeypatch):
        fake_server = _make_fake_server(started=True)

        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_codex_binary",
            lambda: "/fake/bin/codex",
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_free_port",
            lambda: 54321,
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._spawn_proxy_thread",
            _stub_spawn_proxy(fake_server),
        )

        def raise_sigint(cmd, env, check):
            raise KeyboardInterrupt()
        monkeypatch.setattr(subprocess, "run", raise_sigint)

        exit_code = launch_codex(
            model="m", base_url="u", api_key="k",
            port=None, timeout=None, codex_args=[],
        )

        assert exit_code == _EXIT_SIGINT
        assert fake_server.should_exit is True

    def test_strips_leading_double_dash_from_codex_args(self, monkeypatch, tmp_path):
        """``argparse.REMAINDER`` keeps the ``--`` sentinel in the captured
        list, so ``launch codex ... -- exec hi`` produces
        ``['--', 'exec', 'hi']``. The handler must strip the leading ``--``
        before forwarding so codex doesn't receive a bare ``--`` arg.
        """
        from switchyard.cli.switchyard_v2_cli import (
            _build_parser,
            _cmd_launch_codex,
        )

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex",
            "--model", "nvidia/moonshotai/kimi-k2.5",
            "--api-key", "sk-test",
            "--", "exec", "hi",
        ])
        assert args.codex_args == ["--", "exec", "hi"]  # argparse kept '--'

        captured: dict = {}

        def fake_launch(**kwargs):
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setenv("SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "switchyard.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher.launch_codex",
            fake_launch,
        )

        with pytest.raises(SystemExit):
            _cmd_launch_codex(args)

        # Handler stripped the '--' before forwarding.
        assert captured["codex_args"] == ["exec", "hi"]

    def test_missing_model_raises_systemexit(self, monkeypatch, tmp_path):
        """A configured model or ``--model`` is required."""
        from switchyard.cli.switchyard_v2_cli import (
            _build_parser,
            _cmd_launch_codex,
        )

        monkeypatch.setenv("SWITCHYARD_CONFIG_DIR", str(tmp_path))
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--api-key", "sk-test",
        ])
        with pytest.raises(SystemExit, match="pass --model"):
            _cmd_launch_codex(args)

    def test_proxy_never_ready_returns_error(self, monkeypatch):
        fake_server = _make_fake_server(started=False)  # never flips to True

        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_codex_binary",
            lambda: "/fake/bin/codex",
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_free_port",
            lambda: 54321,
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._spawn_proxy_thread",
            _stub_spawn_proxy(fake_server),
        )
        # Override the autouse readiness mock to simulate a timeout.
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._wait_ready",
            lambda port, timeout_s=10.0: False,
        )

        def _should_not_run(*args, **kwargs):
            raise AssertionError("codex spawned despite proxy not ready")
        monkeypatch.setattr(subprocess, "run", _should_not_run)

        exit_code = launch_codex(
            model="m", base_url="u", api_key="k",
            port=None, timeout=None, codex_args=[],
        )
        assert exit_code == 1
        assert fake_server.should_exit is True

    def test_uses_openai_translation_chain(self, monkeypatch):
        """Codex always speaks Responses API → backend always
        ``OpenAILLMBackend`` (no probe, no native passthrough).
        """
        from switchyard.lib.backends.openai_llm_backend import (
            OpenAILLMBackend,
        )
        from switchyard.lib.backends.stats_llm_backend import StatsLLMBackend
        from switchyard.lib.processors.stats_response_processor_accumulator import (
            StatsResponseProcessor,
        )

        captured_switchyard: dict = {}

        def stub_spawn(switchyard, port):
            captured_switchyard["switchyard"] = switchyard
            captured_switchyard["backend"] = switchyard._backend
            return _make_fake_server(started=True), MagicMock()

        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_codex_binary",
            lambda: "/fake/bin/codex",
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_free_port",
            lambda: 54321,
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._spawn_proxy_thread",
            stub_spawn,
        )
        monkeypatch.setattr(
            subprocess, "run",
            lambda cmd, env, check: subprocess.CompletedProcess(cmd, returncode=0),
        )

        launch_codex(
            model="nvidia/moonshotai/kimi-k2.5",
            base_url="https://inference-api.nvidia.com/v1",
            api_key="sk-test",
            port=None, timeout=None, codex_args=[],
        )
        assert isinstance(captured_switchyard["backend"], StatsLLMBackend)
        assert isinstance(captured_switchyard["backend"]._inner, OpenAILLMBackend)
        assert any(
            isinstance(component, StatsResponseProcessor)
            for component in captured_switchyard["switchyard"].iter_components()
        )

    def test_tty_mode_wraps_codex_with_stats_footer(self, monkeypatch):
        """Interactive Codex launches should get the same Switchyard footer."""
        captured: dict = {}

        class FakeShellTUI:
            def __init__(self, command, footer_fn, footer_height, env):
                captured["command"] = command
                captured["footer_fn"] = footer_fn
                captured["footer_height"] = footer_height
                captured["env"] = env

            def run(self):
                return 0

        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_codex_binary",
            lambda: "/fake/bin/codex",
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_free_port",
            lambda: 54321,
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._spawn_proxy_thread",
            _stub_spawn_proxy(_make_fake_server(started=True)),
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher.stdin_is_tty",
            lambda: True,
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher.ShellTUI",
            FakeShellTUI,
        )

        exit_code = launch_codex(
            model="nvidia/moonshotai/kimi-k2.5",
            base_url="https://inference-api.nvidia.com/v1",
            api_key="sk-test",
            port=None,
            timeout=None,
            codex_args=["exec", "hi"],
        )

        assert exit_code == 0
        assert captured["command"][0] == "/fake/bin/codex"
        assert captured["command"][-4:] == [
            "-m",
            "nvidia/moonshotai/kimi-k2.5",
            "exec",
            "hi",
        ]
        assert captured["footer_height"] == 1
        rows = captured["footer_fn"](120)
        assert len(rows) == 1
        assert "switchyard" in rows[0][0]
        assert captured["env"]["OPENAI_API_KEY"] == "switchyard"

    def test_random_routing_uses_random_backend(self, monkeypatch):
        """Codex can launch against a stats-wrapped random-routing Switchyard."""
        from switchyard.lib.backends.stats_llm_backend import (
            StatsLLMBackend,
        )
        from switchyard.lib.factories.random_routing import (
            RandomRoutingLLMBackend,
        )

        captured_switchyard: dict = {}

        def stub_spawn(switchyard, port):
            captured_switchyard["switchyard"] = switchyard
            captured_switchyard["backend"] = switchyard._backend
            return _make_fake_server(started=True), MagicMock()

        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_codex_binary",
            lambda: "/fake/bin/codex",
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._find_free_port",
            lambda: 54321,
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher._spawn_proxy_thread",
            stub_spawn,
        )
        monkeypatch.setattr(
            subprocess, "run",
            lambda cmd, env, check: subprocess.CompletedProcess(cmd, returncode=0),
        )

        config = RandomRoutingConfig(
            strong=BackendTier(
                model="strong/model",
                backend_format=BackendFormat.OPENAI,
                api_key="sk-test",
                base_url="https://inference-api.nvidia.com/v1",
            ),
            weak=BackendTier(
                model="weak/model",
                backend_format=BackendFormat.OPENAI,
                api_key="sk-test",
                base_url="https://inference-api.nvidia.com/v1",
            ),
            strong_probability=0.25,
        )
        launch_codex_random_routing(config=config, port=None, codex_args=[])

        backend = captured_switchyard["backend"]
        assert isinstance(backend, StatsLLMBackend)
        assert isinstance(backend._inner, RandomRoutingLLMBackend)
        assert any(
            isinstance(component, RandomRoutingRequestProcessor)
            for component in captured_switchyard["switchyard"].iter_components()
        )
