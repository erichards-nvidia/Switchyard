"""Tests for the ``nemo-switchyard`` V2 CLI.

Exercises the V2 unified CLI:

- :func:`_build_parser` registers every expected subcommand.
- ``random-routing`` flag parsing, defaults, and error paths.
- :func:`_parse_reasoning_effort` CLI-string → ``ReasoningEffort | None`` mapping.
- :func:`_build_random_routing_tier` honours per-tier overrides and falls
  back to shared credentials.
- :func:`_cmd_random_routing` constructs a :class:`RandomRoutingConfig`
  from ``argparse.Namespace``, wires it into
  :class:`SwitchyardV2Recipes.random_routing_recipe`, and delegates to
  :func:`build_and_serve`.

Uvicorn is never started: we patch ``build_and_serve`` and inspect the
switchyard + config it would have served.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from nemo_switchyard.foundation.cli.config.user_config import (
    PRIMARY_TIER,
    WEAK_TIER,
    LaunchConfig,
    LaunchCredentials,
    LaunchRouteConfig,
    LaunchTierEndpointConfig,
    ProviderConfig,
    UserConfig,
    UserCredentials,
    load_user_config,
    load_user_credentials,
    save_user_config,
    save_user_credentials,
)
from nemo_switchyard.foundation.cli.switchyard_v2_cli import (
    _build_parser,
    _build_random_routing_tier,
    _parse_reasoning_effort,
)
from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2
from nemo_switchyard.foundation.usage_cases.random_routing import (
    BackendFormat,
    RandomRoutingLLMBackend,
    RandomRoutingPresets,
)

# Shared minimal args that every ``random-routing`` invocation needs —
# both ``--strong-model`` and ``--weak-model`` are required.
_MIN_ARGS = [
    "random-routing",
    "--strong-model", "strong/m",
    "--weak-model", "weak/m",
]


def _component_endpoints(switchyard: SwitchyardV2) -> list[object]:
    endpoints: list[object] = []
    for component in switchyard.iter_components():
        get_endpoint = getattr(component, "get_endpoint", None)
        if get_endpoint is None:
            continue
        endpoint = get_endpoint()
        if endpoint is not None:
            endpoints.append(endpoint)
    return endpoints


def _unwrap_backend(switchyard: SwitchyardV2) -> object:
    """Return the inner ``RandomRoutingLLMBackend`` from a switchyard.

    ``RandomRoutingFactory`` wraps the inner backend with
    :class:`StatsLLMBackend` when ``enable_stats=True`` (the default),
    so ``switchyard._backend`` is a ``StatsLLMBackend`` and the
    real router lives at ``._inner``.  Tests that want to inspect
    the router config / instance call this helper.
    """
    backend = switchyard._backend  # type: ignore[attr-defined]
    return getattr(backend, "_inner", backend)


# ---------------------------------------------------------------------------
# Parser structure
# ---------------------------------------------------------------------------


class TestParserStructure:
    """The V2 parser exposes every expected subcommand."""

    def test_passthrough_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["passthrough"])
        assert hasattr(args, "func")

    def test_random_routing_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args([*_MIN_ARGS])
        assert hasattr(args, "func")
        assert args.func.__name__ == "_cmd_random_routing"

    def test_configure_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["configure", "--show"])
        assert hasattr(args, "func")
        assert args.func.__name__ == "_cmd_configure"

    def test_launch_claude_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["launch", "claude", "--model", "m"])
        assert hasattr(args, "func")

    def test_status_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["status"])
        assert hasattr(args, "func")
        assert args.func.__name__ == "_cmd_status"

    def test_models_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["models"])
        assert hasattr(args, "func")
        assert args.func.__name__ == "_cmd_models"

    def test_no_subcommand_has_no_func(self):
        parser = _build_parser()
        args = parser.parse_args([])
        assert not hasattr(args, "func")


# ---------------------------------------------------------------------------
# Configure subcommand
# ---------------------------------------------------------------------------


class TestConfigureCommand:
    """``nemo-switchyard configure`` persists launcher defaults."""

    def test_noninteractive_configure_with_explicit_values(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.is_interactive_terminal",
            lambda: False,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.discover_models",
            lambda *_args, **_kwargs: [],
        )

        parser = _build_parser()
        args = parser.parse_args([
            "configure",
            "--api-key", "sk-test",
            "--base-url", "https://example.test/v1",
            "--claude-model", "aws/anthropic/bedrock-claude-opus-4-7",
            "--codex-model", "openai/openai/openai/gpt-5.5",
            "--claude-reasoning-effort", "high",
        ])
        args.func(args)

        config = load_user_config(tmp_path)
        credentials = load_user_credentials(tmp_path)
        assert config.provider("nvidia").base_url == "https://example.test/v1"
        assert config.launch_target("claude").model == (
            "aws/anthropic/bedrock-claude-opus-4-7"
        )
        assert config.launch_target("claude").reasoning_effort == "high"
        assert config.launch_target("claude").effective_route().type == "single"
        assert config.launch_target("codex").model == "openai/openai/openai/gpt-5.5"
        assert credentials.api_key("nvidia") == "sk-test"

    def test_noninteractive_configure_random_route(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.is_interactive_terminal",
            lambda: False,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.discover_models",
            lambda *_args, **_kwargs: [],
        )

        parser = _build_parser()
        args = parser.parse_args([
            "configure",
            "--target", "claude",
            "--api-key", "sk-test",
            "--claude-model", "strong/model",
            "--claude-routing", "random",
            "--claude-weak-model", "weak/model",
            "--claude-strong-probability", "0.25",
        ])
        args.func(args)

        route = load_user_config(tmp_path).launch_target("claude").effective_route()
        assert route.type == "random"
        assert route.model == "strong/model"
        assert route.weak_model == "weak/model"
        assert route.strong_probability == 0.25

    def test_noninteractive_configure_random_route_endpoint_overrides(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.is_interactive_terminal",
            lambda: False,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.discover_models",
            lambda *_args, **_kwargs: [],
        )

        parser = _build_parser()
        args = parser.parse_args([
            "configure",
            "--target", "codex",
            "--api-key", "sk-default",
            "--base-url", "https://default.example/v1",
            "--codex-model", "strong/model",
            "--codex-base-url", "https://strong.example/v1",
            "--codex-api-key", "sk-strong",
            "--codex-routing", "random",
            "--codex-weak-model", "weak/model",
            "--codex-weak-base-url", "https://weak.example/v1",
            "--codex-weak-api-key", "sk-weak",
        ])
        args.func(args)

        config = load_user_config(tmp_path)
        credentials = load_user_credentials(tmp_path)
        route = config.launch_target("codex").effective_route()
        assert route.endpoint(PRIMARY_TIER).base_url == "https://strong.example/v1"
        assert route.endpoint(WEAK_TIER).base_url == "https://weak.example/v1"
        codex_credentials = credentials.launch_target("codex")
        assert codex_credentials.api_key(PRIMARY_TIER) == "sk-strong"
        assert codex_credentials.api_key(WEAK_TIER) == "sk-weak"

    def test_configure_show_human_readable_by_default(
        self, monkeypatch, tmp_path, capsys,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        save_user_config(
            UserConfig(
                providers={"nvidia": ProviderConfig(base_url="https://example.test/v1")},
                launch={
                    "claude": LaunchConfig(
                        route=LaunchRouteConfig(
                            type="random",
                            model="strong/model",
                            weak_model="weak/model",
                            strong_probability=0.5,
                        ),
                    ),
                },
            ),
            config_dir=tmp_path,
        )
        save_user_credentials(
            UserCredentials(api_keys={"nvidia": "sk-test"}),
            config_dir=tmp_path,
        )

        parser = _build_parser()
        args = parser.parse_args(["configure", "--show"])
        args.func(args)
        out = capsys.readouterr().out

        assert "Switchyard config" in out
        assert "Launch defaults" in out
        assert "route: random" in out
        assert "weak model: weak/model" in out

    def test_configure_show_json_opt_in(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        save_user_config(
            UserConfig(
                providers={"nvidia": ProviderConfig(base_url="https://example.test/v1")},
            ),
            config_dir=tmp_path,
        )

        parser = _build_parser()
        args = parser.parse_args(["configure", "--show", "--json"])
        args.func(args)
        snapshot = json.loads(capsys.readouterr().out)

        assert snapshot["default_provider"] == "nvidia"

    def test_configure_target_claude_does_not_require_codex(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.is_interactive_terminal",
            lambda: False,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.discover_models",
            lambda *_args, **_kwargs: [],
        )

        parser = _build_parser()
        args = parser.parse_args([
            "configure",
            "--target", "claude",
            "--api-key", "sk-test",
            "--claude-model", "aws/anthropic/bedrock-claude-opus-4-7",
        ])
        args.func(args)

        config = load_user_config(tmp_path)
        assert config.launch_target("claude").model == (
            "aws/anthropic/bedrock-claude-opus-4-7"
        )
        assert config.launch_target("codex").model is None


# ---------------------------------------------------------------------------
# ``random-routing`` flag parsing
# ---------------------------------------------------------------------------


class TestRandomRoutingArgs:
    """``random-routing`` accepts every documented flag with the right defaults."""

    def test_defaults(self):
        parser = _build_parser()
        args = parser.parse_args([*_MIN_ARGS])
        assert args.strong_model == "strong/m"
        assert args.weak_model == "weak/m"
        assert args.strong_backend_format == "openai"
        assert args.weak_backend_format == "openai"
        assert args.strong_probability == 0.5
        # Both tiers default to ``high`` because coding is the primary
        # workload. Models that reject reasoning tuning should be
        # configured with ``--*-reasoning-effort none``.
        assert args.strong_reasoning_effort == "high"
        assert args.weak_reasoning_effort == "high"
        assert args.strong_max_output_tokens == 128000
        assert args.weak_max_output_tokens == 128000
        assert args.strong_api_key is None
        assert args.strong_api_base is None
        assert args.weak_api_key is None
        assert args.weak_api_base is None
        assert args.api_key is None
        assert args.base_url is None
        assert args.timeout is None
        assert args.disable_stats is False
        assert args.host == "0.0.0.0"
        assert args.port is None

    def test_all_flags(self):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--strong-backend-format", "anthropic",
            "--weak-backend-format", "openai",
            "--strong-probability", "0.75",
            "--strong-reasoning-effort", "xhigh",
            "--weak-reasoning-effort", "low",
            "--strong-max-output-tokens", "65536",
            "--weak-max-output-tokens", "16000",
            "--strong-api-key", "sk-strong",
            "--strong-api-base", "https://anthropic.example/",
            "--weak-api-key", "sk-weak",
            "--weak-api-base", "https://openai.example/v1",
            "--api-key", "sk-shared",
            "--base-url", "https://shared.example/v1",
            "--timeout", "30",
            "--disable-stats",
            "--port", "4001",
        ])
        assert args.strong_backend_format == "anthropic"
        assert args.weak_backend_format == "openai"
        assert args.strong_probability == 0.75
        assert args.strong_reasoning_effort == "xhigh"
        assert args.weak_reasoning_effort == "low"
        assert args.strong_max_output_tokens == 65536
        assert args.weak_max_output_tokens == 16000
        assert args.strong_api_key == "sk-strong"
        assert args.strong_api_base == "https://anthropic.example/"
        assert args.weak_api_key == "sk-weak"
        assert args.weak_api_base == "https://openai.example/v1"
        assert args.api_key == "sk-shared"
        assert args.base_url == "https://shared.example/v1"
        assert args.timeout == 30
        assert args.disable_stats is True
        assert args.port == 4001

    def test_strong_and_weak_models_optional_at_parse_time(self):
        """Parser no longer enforces --strong-model / --weak-model — the
        ``--preset`` path leaves them unset.  Semantic requirement is
        checked in :func:`_cmd_random_routing`; see
        :class:`TestRandomRoutingPresetExecution` for that path."""
        parser = _build_parser()
        args = parser.parse_args(["random-routing"])
        assert args.strong_model is None
        assert args.weak_model is None
        assert args.preset is None

    def test_unknown_backend_format_rejected(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([*_MIN_ARGS, "--strong-backend-format", "foo"])

    def test_unknown_reasoning_effort_rejected(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([*_MIN_ARGS, "--strong-reasoning-effort", "ultra"])


# ---------------------------------------------------------------------------
# ``random-routing --preset`` flag parsing
# ---------------------------------------------------------------------------


class TestRandomRoutingPresetParsing:
    """The ``--preset`` flag accepts every id in RECIPES, rejects others."""

    def test_preset_default_is_none(self):
        parser = _build_parser()
        args = parser.parse_args([*_MIN_ARGS])
        assert args.preset is None

    @pytest.mark.parametrize(
        "recipe_id", RandomRoutingPresets.RECIPES,
    )
    def test_valid_preset_accepted(self, recipe_id):
        parser = _build_parser()
        # Presets make --strong-model / --weak-model optional.
        args = parser.parse_args(["random-routing", "--preset", recipe_id])
        assert args.preset == recipe_id

    def test_unknown_preset_rejected_by_choices(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["random-routing", "--preset", "bogus_pair"])


# ---------------------------------------------------------------------------
# ``random-routing --preset`` execution path
# ---------------------------------------------------------------------------


class TestRandomRoutingPresetExecution:
    """``_cmd_random_routing`` with ``--preset`` dispatches via the factory."""

    def _config_from_switchyard(self, switchyard):
        return _unwrap_backend(switchyard)._config  # type: ignore[attr-defined]

    def test_preset_builds_config_from_factory(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            "random-routing",
            "--preset", "opus_nemotron_super",
            "--api-key", "sk-test",
        ])
        args.func(args)

        config = self._config_from_switchyard(_patched.call_args[0][1])
        expected = RandomRoutingPresets.opus_nemotron_super(api_key="sk-test")
        assert config.strong.model == expected.strong.model
        assert config.weak.model == expected.weak.model
        assert config.strong.tuning == expected.strong.tuning
        assert config.weak.tuning == expected.weak.tuning

    def test_preset_with_strong_probability_override(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            "random-routing",
            "--preset", "gpt5_nemotron_super",
            "--api-key", "sk-test",
            "--strong-probability", "0.2",
        ])
        args.func(args)

        config = self._config_from_switchyard(_patched.call_args[0][1])
        assert config.strong_probability == 0.2

    def test_preset_with_base_url_override(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            "random-routing",
            "--preset", "opus_kimi",
            "--api-key", "sk-test",
            "--base-url", "https://custom.example/v1",
        ])
        args.func(args)

        config = self._config_from_switchyard(_patched.call_args[0][1])
        assert config.strong.base_url == "https://custom.example/v1"
        assert config.weak.base_url == "https://custom.example/v1"

    def test_preset_disable_stats_propagates(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            "random-routing",
            "--preset", "opus_nemotron_super",
            "--api-key", "sk-test",
            "--disable-stats",
        ])
        args.func(args)

        config = self._config_from_switchyard(_patched.call_args[0][1])
        # Preset factory returns ``enable_stats=True``; the CLI must
        # rebuild with ``False`` when ``--disable-stats`` is set.
        assert config.enable_stats is False

    def test_preset_without_stats_flag_keeps_stats_on(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            "random-routing",
            "--preset", "opus_nemotron_super",
            "--api-key", "sk-test",
        ])
        args.func(args)

        switchyard = _patched.call_args[0][1]
        config = self._config_from_switchyard(switchyard)
        assert config.enable_stats is True
        assert _component_endpoints(switchyard) != []

    @pytest.mark.parametrize(
        "conflicting_flag,value",
        [
            ("--strong-model", "custom/strong"),
            ("--weak-model", "custom/weak"),
            ("--strong-api-key", "sk-strong"),
            ("--strong-api-base", "https://strong.example"),
            ("--weak-api-key", "sk-weak"),
            ("--weak-api-base", "https://weak.example"),
        ],
    )
    def test_preset_conflicts_with_per_tier_flags(
        self, _patched, conflicting_flag, value,
    ):
        parser = _build_parser()
        args = parser.parse_args([
            "random-routing",
            "--preset", "opus_nemotron_super",
            "--api-key", "sk-test",
            conflicting_flag, value,
        ])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert conflicting_flag in str(exc_info.value)

    def test_missing_preset_and_models_errors(self, _patched):
        """No ``--preset`` and no ``--strong-model`` → SystemExit."""
        parser = _build_parser()
        args = parser.parse_args([
            "random-routing",
            "--api-key", "sk-test",
        ])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert "preset" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# _parse_reasoning_effort
# ---------------------------------------------------------------------------


class TestParseReasoningEffort:
    """``none`` means passthrough; every other string must match a wire value."""

    def test_none_is_passthrough(self):
        assert _parse_reasoning_effort("none") is None

    @pytest.mark.parametrize(
        "value,expected",
        [
            ("disabled", ReasoningEffort.DISABLED),
            ("low", ReasoningEffort.LOW),
            ("medium", ReasoningEffort.MEDIUM),
            ("high", ReasoningEffort.HIGH),
            ("xhigh", ReasoningEffort.XHIGH),
            ("max", ReasoningEffort.MAX),
        ],
    )
    def test_wire_values(self, value, expected):
        assert _parse_reasoning_effort(value) is expected

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            _parse_reasoning_effort("nope")


# ---------------------------------------------------------------------------
# _build_random_routing_tier
# ---------------------------------------------------------------------------


class TestBuildBackendTier:
    """Per-tier credential overrides win; empties fall back to shared."""

    def test_per_tier_overrides(self):
        tier = _build_random_routing_tier(
            label="strong",
            model="strong/m",
            backend_format="openai",
            tier_api_key="tier-key",
            tier_api_base="https://tier.example/v1",
            shared_api_key="shared-key",
            shared_api_base="https://shared.example/v1",
            max_output_tokens=1000,
            reasoning_effort="high",
            timeout=10.0,
        )
        assert tier.model == "strong/m"
        assert tier.backend_format is BackendFormat.OPENAI
        assert tier.api_key == "tier-key"
        assert tier.base_url == "https://tier.example/v1"
        assert tier.timeout == 10.0
        assert tier.tuning == LLMBackendTuning(
            max_output_tokens=1000,
            reasoning_effort=ReasoningEffort.HIGH,
        )

    def test_shared_fallback_when_tier_unset(self):
        tier = _build_random_routing_tier(
            label="weak",
            model="weak/m",
            backend_format="openai",
            tier_api_key=None,
            tier_api_base=None,
            shared_api_key="shared-key",
            shared_api_base="https://shared.example/v1",
            max_output_tokens=None,
            reasoning_effort="none",
            timeout=None,
        )
        assert tier.api_key == "shared-key"
        assert tier.base_url == "https://shared.example/v1"
        # ``reasoning_effort="none"`` → tuning.reasoning_effort is None
        assert tier.tuning.reasoning_effort is None
        assert tier.tuning.max_output_tokens is None

    def test_anthropic_backend_format(self):
        tier = _build_random_routing_tier(
            label="strong",
            model="claude-opus-4-7",
            backend_format="anthropic",
            tier_api_key="sk-anth",
            tier_api_base="https://api.anthropic.com",
            shared_api_key=None,
            shared_api_base=None,
            max_output_tokens=32000,
            reasoning_effort="xhigh",
            timeout=None,
        )
        assert tier.backend_format is BackendFormat.ANTHROPIC
        assert tier.tuning.reasoning_effort is ReasoningEffort.XHIGH


# ---------------------------------------------------------------------------
# _cmd_random_routing execution
# ---------------------------------------------------------------------------


@pytest.fixture
def _patched(monkeypatch):
    """Patch secrets, env, and server wire-up so execution stays in-process."""
    # Don't let a real secrets.json or env var bleed into the test.
    monkeypatch.setattr(
        "nemo_switchyard.foundation.cli.switchyard_v2_cli.resolve_config_with_secrets",
        lambda args, **_kw: (getattr(args, "api_key", None), getattr(args, "api_base", None)),
    )
    mock_serve = MagicMock()
    monkeypatch.setattr(
        "nemo_switchyard.foundation.cli.switchyard_v2_cli.build_and_serve",
        mock_serve,
    )
    return mock_serve


class TestRandomRoutingExecution:
    """``_cmd_random_routing`` builds the expected switchyard + config."""

    def test_default_config_wires_random_routing_recipe(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--api-key", "sk-test",
        ])
        args.func(args)

        assert _patched.called
        called_args, called_kwargs = _patched.call_args
        forwarded_args = called_args[0]
        switchyard = called_args[1]
        assert forwarded_args is args
        # ``random-routing`` mounts every inbound endpoint by default
        # so Claude Code (``/v1/messages``), OpenAI chat clients, and
        # OpenAI Responses clients can all hit the same server
        # without the operator having to remember ``--inbound both``.
        # See :func:`_cmd_random_routing`'s inline justification.
        assert called_kwargs["inbound_default"] == "both"
        # Shape: SwitchyardV2 with RandomRoutingLLMBackend (wrapped in
        # StatsLLMBackend when stats are on, which is the default).
        assert isinstance(switchyard, SwitchyardV2)
        assert isinstance(_unwrap_backend(switchyard), RandomRoutingLLMBackend)

    def test_config_wires_all_cli_flags(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--strong-backend-format", "anthropic",
            "--weak-backend-format", "openai",
            "--strong-probability", "0.25",
            "--strong-reasoning-effort", "high",
            "--weak-reasoning-effort", "disabled",
            "--strong-max-output-tokens", "4000",
            "--weak-max-output-tokens", "2000",
            "--strong-api-key", "sk-strong",
            "--strong-api-base", "https://anthropic.example",
            "--weak-api-key", "sk-weak",
            "--weak-api-base", "https://openai.example/v1",
            "--disable-stats",
        ])
        args.func(args)

        switchyard = _patched.call_args[0][1]
        config = _unwrap_backend(switchyard)._config  # type: ignore[attr-defined]

        assert config.strong_probability == 0.25
        assert config.enable_stats is False
        assert config.strong.model == "strong/m"
        assert config.strong.backend_format is BackendFormat.ANTHROPIC
        assert config.strong.api_key == "sk-strong"
        assert config.strong.base_url == "https://anthropic.example"
        assert config.strong.tuning.max_output_tokens == 4000
        assert config.strong.tuning.reasoning_effort is ReasoningEffort.HIGH

        assert config.weak.model == "weak/m"
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.weak.api_key == "sk-weak"
        assert config.weak.base_url == "https://openai.example/v1"
        assert config.weak.tuning.max_output_tokens == 2000
        assert config.weak.tuning.reasoning_effort is ReasoningEffort.DISABLED

    def test_shared_credentials_reach_both_tiers(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--api-key", "sk-shared",
            "--base-url", "https://shared.example/v1",
        ])
        args.func(args)

        config = _unwrap_backend(_patched.call_args[0][1])._config  # type: ignore[attr-defined]
        assert config.strong.api_key == "sk-shared"
        assert config.strong.base_url == "https://shared.example/v1"
        assert config.weak.api_key == "sk-shared"
        assert config.weak.base_url == "https://shared.example/v1"

    def test_per_tier_overrides_win_over_shared(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--api-key", "sk-shared",
            "--base-url", "https://shared.example/v1",
            "--strong-api-key", "sk-strong",
            "--strong-api-base", "https://strong.example/v1",
        ])
        args.func(args)

        config = _unwrap_backend(_patched.call_args[0][1])._config  # type: ignore[attr-defined]
        # Strong uses per-tier overrides.
        assert config.strong.api_key == "sk-strong"
        assert config.strong.base_url == "https://strong.example/v1"
        # Weak inherits shared.
        assert config.weak.api_key == "sk-shared"
        assert config.weak.base_url == "https://shared.example/v1"

    def test_reasoning_effort_none_is_passthrough(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--strong-reasoning-effort", "none",
            "--weak-reasoning-effort", "none",
            "--api-key", "sk-test",
        ])
        args.func(args)

        config = _unwrap_backend(_patched.call_args[0][1])._config  # type: ignore[attr-defined]
        assert config.strong.tuning.reasoning_effort is None
        assert config.weak.tuning.reasoning_effort is None

    def test_invalid_strong_probability_raises(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--strong-probability", "2.0",
            "--api-key", "sk-test",
        ])
        # Validation happens in ``RandomRoutingConfig.__post_init__`` —
        # surfaces as a CLI-time ``ValueError``.
        with pytest.raises(ValueError, match="strong_probability"):
            args.func(args)

    def test_anthropic_strong_rejects_xhigh_on_openai_tier(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            # Keep backend_format=openai (default) but demand XHIGH
            # reasoning — OpenAILLMBackend rejects XHIGH/MAX at
            # construction time.
            "--strong-reasoning-effort", "xhigh",
            "--api-key", "sk-test",
        ])
        with pytest.raises(ValueError):
            args.func(args)

    def test_disable_stats_propagates(self, _patched):
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--disable-stats",
            "--api-key", "sk-test",
        ])
        args.func(args)

        switchyard = _patched.call_args[0][1]
        # Stats are now contributed by StatsResponseProcessor, not the
        # backend. With --disable-stats, no component contributes an endpoint.
        assert _component_endpoints(switchyard) == []

    def test_inbound_default_both(self, _patched):
        """Default ``--inbound`` is None → build_and_serve gets ``both``.

        Was ``openai`` historically, which silently 404'd
        ``/v1/messages`` for Claude Code clients — see the regression
        commit for the preset UX fix.
        """
        parser = _build_parser()
        args = parser.parse_args([*_MIN_ARGS, "--api-key", "sk-test"])
        args.func(args)
        assert _patched.call_args.kwargs["inbound_default"] == "both"

    def test_inbound_override_honoured(self, _patched):
        """Explicit ``--inbound anthropic`` reaches ``build_and_serve``.

        After the preset UX fix, the CLI always passes ``inbound_default=
        "both"`` and ``build_and_serve`` resolves the final value via
        ``args.inbound or inbound_default``.  So the override is
        honoured via the forwarded ``args.inbound`` attribute, not the
        ``inbound_default`` kwarg.
        """
        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--inbound", "anthropic",
            "--api-key", "sk-test",
        ])
        args.func(args)
        forwarded_args = _patched.call_args[0][0]
        assert forwarded_args.inbound == "anthropic"
        # Fallback remains ``both`` — only kicks in when args.inbound is None.
        assert _patched.call_args.kwargs["inbound_default"] == "both"


# ---------------------------------------------------------------------------
# Credential resolution boundary
# ---------------------------------------------------------------------------


class TestCredentialResolution:
    """``--base-url`` is aliased onto ``args.api_base`` before secrets lookup."""

    def test_base_url_aliased_to_api_base(self, monkeypatch):
        captured: dict[str, object] = {}

        def fake_resolve(args, **kwargs):
            captured["api_base"] = getattr(args, "api_base", None)
            captured["api_key"] = getattr(args, "api_key", None)
            captured["kwargs"] = kwargs
            return args.api_key, args.api_base

        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.switchyard_v2_cli."
            "resolve_config_with_secrets",
            fake_resolve,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.switchyard_v2_cli.build_and_serve",
            MagicMock(),
        )

        parser = _build_parser()
        args = parser.parse_args([
            *_MIN_ARGS,
            "--api-key", "sk-shared",
            "--base-url", "https://shared.example/v1",
        ])
        args.func(args)

        # ``--base-url`` is the V2 surface name; the shared secrets
        # helper expects ``args.api_base``.  ``_cmd_random_routing``
        # aliases it before the call.
        assert captured["api_base"] == "https://shared.example/v1"
        assert captured["api_key"] == "sk-shared"
        # Expect NVIDIA env vars to be prioritised.
        assert captured["kwargs"]["api_key_env_vars"] == (
            "NVIDIA_API_KEY", "OPENAI_API_KEY",
        )
        assert captured["kwargs"]["base_url_env_vars"] == (
            "NVIDIA_BASE_URL", "OPENAI_BASE_URL",
        )
        assert captured["kwargs"]["secrets_section_priority"] == ("nvidia",)


# ---------------------------------------------------------------------------
# ``status`` and ``models`` commands
# ---------------------------------------------------------------------------


class TestStatusCommand:
    def test_status_prints_saved_routes_and_binaries(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        for env_var in (
            "NVIDIA_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "NVIDIA_BASE_URL",
            "OPENAI_BASE_URL",
        ):
            monkeypatch.delenv(env_var, raising=False)
        save_user_config(
            UserConfig(
                providers={"nvidia": ProviderConfig(base_url="https://example.test/v1")},
                launch={
                    "codex": LaunchConfig(
                        route=LaunchRouteConfig(
                            type="single",
                            model="openai/openai/openai/gpt-5.5",
                        ),
                    ),
                },
            ),
            config_dir=tmp_path,
        )
        save_user_credentials(
            UserCredentials(api_keys={"nvidia": "sk-test"}),
            config_dir=tmp_path,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.status._find_claude_binary",
            lambda: "/bin/claude",
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.status._find_codex_binary",
            lambda: "/bin/codex",
        )

        parser = _build_parser()
        args = parser.parse_args(["status"])
        args.func(args)
        out = capsys.readouterr().out

        assert "Switchyard status" in out
        assert "API key source: nvidia credentials" in out
        assert "codex:" in out
        assert "model: openai/openai/openai/gpt-5.5" in out
        assert "claude: /bin/claude" in out
        assert "codex: /bin/codex" in out


class TestModelsCommand:
    def test_models_lists_ranked_target_results(self, monkeypatch, capsys):
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.switchyard_v2_cli.fetch_model_ids",
            lambda **_kwargs: [
                "nvidia/nvidia/nemotron-3-super-v3",
                "azure/anthropic/claude-opus-4-7",
                "openai/openai/openai/gpt-5.5",
            ],
        )

        parser = _build_parser()
        args = parser.parse_args([
            "models",
            "--target", "claude",
            "--query", "claude",
            "--api-key", "sk-test",
        ])
        args.func(args)
        out = capsys.readouterr().out

        assert "Models (claude)" in out
        assert "azure/anthropic/claude-opus-4-7" in out
        assert "openai/openai/openai/gpt-5.5" not in out


# ---------------------------------------------------------------------------
# End-to-end: a preset-built server serves all three V2 inbound endpoints
# ---------------------------------------------------------------------------


class TestPresetMountsAllInboundEndpoints:
    """Regression: a CLI preset invocation must mount ``/v1/messages``.

    The preset use case is overwhelmingly "point Claude Code at the
    router".  A silent default of ``--inbound openai`` dropped
    ``/v1/messages`` from the route table and produced a 404 on every
    Claude Code request — making the preset feel broken.  This test
    reconstructs the exact server wiring the CLI would use and
    asserts all three V2 inbound endpoints are on the app.
    """

    def test_preset_server_exposes_openai_anthropic_and_responses(self, _patched):
        # Drive the CLI exactly as an operator would.
        parser = _build_parser()
        args = parser.parse_args([
            "random-routing",
            "--preset", "opus_nemotron_super",
            "--api-key", "sk-test",
        ])
        args.func(args)

        # Pull what ``_cmd_random_routing`` handed to ``build_and_serve``.
        # ``inbound_default`` is the piece the CLI controls; the endpoint
        # factory below derives the mount set from it.
        called_args, called_kwargs = _patched.call_args
        switchyard = called_args[1]
        inbound_default = called_kwargs["inbound_default"]

        # Recreate the exact ``build_endpoints`` call
        # :func:`build_and_serve` would have made — same dispatch,
        # zero mocks in the endpoint path.  This is the integration
        # point that broke before the ``inbound_default="both"`` fix.
        from nemo_switchyard.server.endpoint_sets import (
            InboundFormat,
            build_endpoints,
        )
        endpoints = build_endpoints(
            InboundFormat(inbound_default), switchyard=switchyard,
        )

        # Mount the endpoint set on a real FastAPI app and inspect the
        # final route table — this is what a live Claude Code request
        # would actually reach.
        from nemo_switchyard.server.server import NemoSwitchyardServer
        from nemo_switchyard.server.server_config import (
            NemoSwitchyardServerConfig,
        )
        app = NemoSwitchyardServer(
            switchyard=switchyard,
            endpoints=endpoints,
            config=NemoSwitchyardServerConfig(host="127.0.0.1", port=0),
        ).create_app()

        registered_paths = {
            route.path for route in app.routes if hasattr(route, "path")
        }
        assert "/v1/chat/completions" in registered_paths
        assert "/v1/messages" in registered_paths, (
            "Preset CLI invocation must mount /v1/messages — otherwise "
            "Claude Code clients (the flagship preset use case) 404."
        )
        assert "/v1/responses" in registered_paths


# ---------------------------------------------------------------------------
# Imports sanity — random-routing types resolve from the public API surface
# ---------------------------------------------------------------------------


def test_public_api_exposes_random_routing_types():
    """Guards against accidental removal from ``nemo_switchyard.__all__``."""
    from nemo_switchyard import (
        BackendFormat as _BackendFormat,
    )
    from nemo_switchyard import (
        BackendTier as _Tier,
    )
    from nemo_switchyard import (
        RandomRoutingConfig as _Config,
    )
    from nemo_switchyard import (
        RandomRoutingLLMBackend as _Backend,
    )

    # Identity check — these must be the same classes we use in the CLI.
    assert _BackendFormat is BackendFormat
    assert _Config.__name__ == "RandomRoutingConfig"
    assert _Backend is RandomRoutingLLMBackend
    assert _Tier.__name__ == "BackendTier"


# ---------------------------------------------------------------------------
# ``launch claude`` subcommand — parser + dispatch
# ---------------------------------------------------------------------------


class TestLaunchClaudeParsing:
    """Flag layout for ``nemo-switchyard launch claude``."""

    def test_model_and_preset_both_optional_at_parse_time(self):
        """Parser allows missing both — validation happens in ``_cmd_launch_claude``."""
        parser = _build_parser()
        args = parser.parse_args(["launch", "claude"])
        assert args.model is None
        assert args.preset is None

    def test_model_alone_parses(self):
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude", "--model", "nvidia/moonshotai/kimi-k2.5",
        ])
        assert args.model == "nvidia/moonshotai/kimi-k2.5"
        assert args.preset is None

    @pytest.mark.parametrize("recipe_id", RandomRoutingPresets.RECIPES)
    def test_every_preset_accepted(self, recipe_id):
        parser = _build_parser()
        args = parser.parse_args(["launch", "claude", "--preset", recipe_id])
        assert args.preset == recipe_id
        assert args.model is None

    def test_unknown_preset_rejected_by_choices(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["launch", "claude", "--preset", "bogus_pair"])

    def test_strong_probability_default(self):
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude", "--preset", "opus_kimi",
        ])
        assert args.strong_probability is None

    def test_strong_probability_override(self):
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude", "--preset", "opus_kimi",
            "--strong-probability", "0.25",
        ])
        assert args.strong_probability == 0.25

    def test_manual_random_route_parses(self):
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--model", "strong/model",
            "--routing", "random",
            "--weak-model", "weak/model",
            "--strong-probability", "0.25",
        ])
        assert args.routing == "random"
        assert args.model == "strong/model"
        assert args.weak_model == "weak/model"
        assert args.strong_probability == 0.25


@pytest.fixture
def _launch_patched(monkeypatch, tmp_path):
    """Stub credential resolution + both launch entrypoints.

    Neither ``launch_claude`` (passthrough) nor
    ``launch_claude_random_routing`` (presets) is allowed to actually
    start uvicorn in tests — we patch both and return the mock pair
    so assertions can inspect which one was called with which args.
    """
    monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        "nemo_switchyard.foundation.cli.launch_command.resolve_launch_connectivity",
        lambda args, **_kw: (
            getattr(args, "api_key", None),
            getattr(args, "base_url", None) or "https://inference-api.nvidia.com/v1",
        ),
    )
    mock_passthrough = MagicMock(return_value=0)
    mock_random = MagicMock(return_value=0)
    monkeypatch.setattr(
        "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude",
        mock_passthrough,
    )
    monkeypatch.setattr(
        "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude_random_routing",
        mock_random,
    )
    return mock_passthrough, mock_random


class TestLaunchClaudeDispatch:
    """``_cmd_launch_claude`` routes to the right launcher by flag combo."""

    def test_model_dispatches_to_passthrough_launcher(self, _launch_patched):
        mock_passthrough, mock_random = _launch_patched
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--model", "nvidia/moonshotai/kimi-k2.5",
            "--api-key", "sk-test",
        ])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        # Successful dispatch — SystemExit carries the launcher's return
        # code (0 from the mock).  Non-zero would signal an error path.
        assert exc_info.value.code == 0

        assert mock_passthrough.called
        assert not mock_random.called
        kwargs = mock_passthrough.call_args.kwargs
        assert kwargs["model"] == "nvidia/moonshotai/kimi-k2.5"
        assert kwargs["api_key"] == "sk-test"

    def test_claude_dry_run_prints_resolved_settings(
        self, monkeypatch, tmp_path, capsys,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        mock_passthrough = MagicMock()
        mock_random = MagicMock()
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude",
            mock_passthrough,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher."
            "launch_claude_random_routing",
            mock_random,
        )

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--model", "strong/model",
            "--dry-run",
            "--api-key", "sk-test",
            "--", "--version",
        ])
        args.func(args)
        out = capsys.readouterr().out

        assert "Switchyard launch dry run: claude" in out
        assert "model: strong/model" in out
        assert "forwarded args: --version" in out
        assert not mock_passthrough.called
        assert not mock_random.called

    def test_configured_model_dispatches_to_passthrough_launcher(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        save_user_config(
            UserConfig(
                providers={
                    "nvidia": ProviderConfig(
                        base_url="https://inference-api.nvidia.com/v1",
                    ),
                },
                launch={
                    "claude": LaunchConfig(
                        model="aws/anthropic/bedrock-claude-opus-4-7",
                        reasoning_effort="high",
                    ),
                },
            ),
            config_dir=tmp_path,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        mock_passthrough = MagicMock(return_value=0)
        mock_random = MagicMock(return_value=0)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude",
            mock_passthrough,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude_random_routing",
            mock_random,
        )

        parser = _build_parser()
        args = parser.parse_args(["launch", "claude"])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert exc_info.value.code == 0

        kwargs = mock_passthrough.call_args.kwargs
        assert kwargs["model"] == "aws/anthropic/bedrock-claude-opus-4-7"
        assert kwargs["reasoning_effort"] is ReasoningEffort.HIGH
        assert not mock_random.called

    def test_configured_random_route_dispatches_to_random_launcher(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        save_user_config(
            UserConfig(
                providers={
                    "nvidia": ProviderConfig(
                        base_url="https://inference-api.nvidia.com/v1",
                    ),
                },
                launch={
                    "claude": LaunchConfig(
                        model="strong/model",
                        route=LaunchRouteConfig(
                            type="random",
                            model="strong/model",
                            weak_model="weak/model",
                            strong_probability=0.25,
                            reasoning_effort="high",
                        ),
                    ),
                },
            ),
            config_dir=tmp_path,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        mock_passthrough = MagicMock(return_value=0)
        mock_random = MagicMock(return_value=0)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude",
            mock_passthrough,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher."
            "launch_claude_random_routing",
            mock_random,
        )

        parser = _build_parser()
        args = parser.parse_args(["launch", "claude"])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert exc_info.value.code == 0

        assert not mock_passthrough.called
        config = mock_random.call_args.kwargs["config"]
        assert config.strong.model == "strong/model"
        assert config.weak.model == "weak/model"
        assert config.strong_probability == 0.25

    def test_single_override_uses_primary_model_from_random_config(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        save_user_config(
            UserConfig(
                launch={
                    "claude": LaunchConfig(
                        route=LaunchRouteConfig(
                            type="random",
                            model="strong/model",
                            weak_model="weak/model",
                        ),
                    ),
                },
            ),
            config_dir=tmp_path,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        mock_passthrough = MagicMock(return_value=0)
        mock_random = MagicMock(return_value=0)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude",
            mock_passthrough,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher."
            "launch_claude_random_routing",
            mock_random,
        )

        parser = _build_parser()
        args = parser.parse_args(["launch", "claude", "--routing", "single"])
        with pytest.raises(SystemExit):
            args.func(args)

        assert not mock_random.called
        assert mock_passthrough.call_args.kwargs["model"] == "strong/model"

    def test_missing_config_auto_runs_interactive_configure(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        for env_var in ("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.load_secrets",
            lambda: {},
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.is_interactive_terminal",
            lambda: True,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.is_interactive_terminal",
            lambda: True,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.discover_models",
            lambda *_args, **_kwargs: [
                "aws/anthropic/bedrock-claude-opus-4-7",
                "openai/openai/openai/gpt-5.5",
            ],
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.command_utils.getpass.getpass",
            lambda _prompt: "sk-test",
        )
        responses = iter(["", "", "", "", ""])
        monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))

        mock_passthrough = MagicMock(return_value=0)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude",
            mock_passthrough,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude_random_routing",
            MagicMock(return_value=0),
        )

        parser = _build_parser()
        args = parser.parse_args(["launch", "claude"])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert exc_info.value.code == 0

        config = load_user_config(tmp_path)
        credentials = load_user_credentials(tmp_path)
        assert config.launch_target("claude").model == (
            "aws/anthropic/bedrock-claude-opus-4-7"
        )
        assert config.launch_target("codex").model is None
        assert credentials.api_key("nvidia") == "sk-test"
        assert mock_passthrough.call_args.kwargs["model"] == (
            "aws/anthropic/bedrock-claude-opus-4-7"
        )

    def test_missing_config_auto_configure_uses_env_api_key_as_editable_default(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setenv("NVIDIA_API_KEY", "sk-env")
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.is_interactive_terminal",
            lambda: True,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.is_interactive_terminal",
            lambda: True,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.discover_models",
            lambda *_args, **_kwargs: [
                "aws/anthropic/bedrock-claude-opus-4-7",
            ],
        )

        captured_default_api_keys: list[str | None] = []

        captured_default_api_key_sources: list[str | None] = []

        def _prompt_default_api_key(
            _wizard,
            existing_api_key: str | None,
            *,
            default_source: str | None = None,
        ) -> str:
            captured_default_api_keys.append(existing_api_key)
            captured_default_api_key_sources.append(default_source)
            return "sk-override"

        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.tui.launch_config_wizard."
            "LaunchConfigWizard.prompt_default_api_key",
            _prompt_default_api_key,
        )
        responses = iter(["", "", "", "", ""])
        monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))

        mock_passthrough = MagicMock(return_value=0)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.launch_claude",
            mock_passthrough,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.claude_code_launcher."
            "launch_claude_random_routing",
            MagicMock(return_value=0),
        )

        parser = _build_parser()
        args = parser.parse_args(["launch", "claude"])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert exc_info.value.code == 0

        credentials = load_user_credentials(tmp_path)
        assert captured_default_api_keys == ["sk-env"]
        assert captured_default_api_key_sources == ["$NVIDIA_API_KEY"]
        assert credentials.api_key("nvidia") == "sk-override"
        assert mock_passthrough.call_args.kwargs["api_key"] == "sk-override"

    def test_missing_codex_model_auto_configures_only_codex(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        save_user_config(
            UserConfig(
                providers={
                    "nvidia": ProviderConfig(
                        base_url="https://inference-api.nvidia.com/v1",
                    ),
                },
                launch={
                    "claude": LaunchConfig(
                        model="aws/anthropic/bedrock-claude-opus-4-7",
                        reasoning_effort="high",
                    ),
                },
            ),
            config_dir=tmp_path,
        )
        save_user_credentials(
            UserCredentials(api_keys={"nvidia": "sk-test"}),
            config_dir=tmp_path,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.is_interactive_terminal",
            lambda: True,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.is_interactive_terminal",
            lambda: True,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.configure_command.discover_models",
            lambda *_args, **_kwargs: ["openai/openai/openai/gpt-5.5"],
        )
        responses = iter(["", "", ""])
        monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))

        mock_codex = MagicMock(return_value=0)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.codex_cli_launcher.launch_codex",
            mock_codex,
        )

        parser = _build_parser()
        args = parser.parse_args(["launch", "codex"])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert exc_info.value.code == 0

        config = load_user_config(tmp_path)
        assert config.launch_target("claude").model == (
            "aws/anthropic/bedrock-claude-opus-4-7"
        )
        assert config.launch_target("codex").model == "openai/openai/openai/gpt-5.5"
        assert mock_codex.call_args.kwargs["model"] == "openai/openai/openai/gpt-5.5"

    def test_preset_dispatches_to_random_routing_launcher(self, _launch_patched):
        mock_passthrough, mock_random = _launch_patched
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--preset", "opus_kimi",
            "--api-key", "sk-test",
            "--strong-probability", "0.25",
        ])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert exc_info.value.code == 0

        assert mock_random.called
        assert not mock_passthrough.called
        kwargs = mock_random.call_args.kwargs
        config = kwargs["config"]
        # Preset identity: opus_kimi pair with the CLI's probability.
        expected = RandomRoutingPresets.opus_kimi(
            api_key="sk-test", strong_probability=0.25,
        )
        assert config.strong.model == expected.strong.model
        assert config.weak.model == expected.weak.model
        assert config.strong_probability == 0.25
        assert config.strong.api_key == "sk-test"

    def test_preset_with_explicit_base_url_passes_through(self, _launch_patched):
        _, mock_random = _launch_patched
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--preset", "opus_kimi",
            "--api-key", "sk-test",
            "--base-url", "https://custom.example/v1",
        ])
        with pytest.raises(SystemExit):
            args.func(args)

        config = mock_random.call_args.kwargs["config"]
        assert config.strong.base_url == "https://custom.example/v1"
        assert config.weak.base_url == "https://custom.example/v1"

    def test_preset_without_base_url_keeps_preset_default(self, _launch_patched):
        _, mock_random = _launch_patched
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--preset", "opus_kimi",
            "--api-key", "sk-test",
        ])
        with pytest.raises(SystemExit):
            args.func(args)

        # Preset's declared default is the NVIDIA Inference Hub URL —
        # the CLI must not silently shadow that with its own default
        # when the user didn't pass ``--base-url``.
        expected = RandomRoutingPresets.opus_kimi(api_key="sk-test")
        config = mock_random.call_args.kwargs["config"]
        assert config.strong.base_url == expected.strong.base_url
        assert config.weak.base_url == expected.weak.base_url

    def test_model_and_preset_conflict_raises(self, _launch_patched):
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--model", "foo",
            "--preset", "opus_kimi",
            "--api-key", "sk-test",
        ])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert "mutually exclusive" in str(exc_info.value)

    def test_missing_model_and_preset_raises(self, _launch_patched):
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--api-key", "sk-test",
        ])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        # Error must name both alternatives so the user knows their fix.
        msg = str(exc_info.value)
        assert "--model" in msg
        assert "--preset" in msg

    def test_claude_args_forwarded_in_passthrough_mode(self, _launch_patched):
        mock_passthrough, _ = _launch_patched
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--model", "foo",
            "--api-key", "sk-test",
            "--", "--version",
        ])
        with pytest.raises(SystemExit):
            args.func(args)
        # Leading ``--`` sentinel is stripped before forwarding.
        assert mock_passthrough.call_args.kwargs["claude_args"] == ["--version"]

    def test_claude_args_forwarded_in_preset_mode(self, _launch_patched):
        _, mock_random = _launch_patched
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "claude",
            "--preset", "opus_kimi",
            "--api-key", "sk-test",
            "--", "--help",
        ])
        with pytest.raises(SystemExit):
            args.func(args)
        assert mock_random.call_args.kwargs["claude_args"] == ["--help"]


class TestLaunchCodexRouting:
    """Codex gets the same first-pass single/random routing surface."""

    def test_manual_random_route_parses(self):
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex",
            "--model", "strong/model",
            "--routing", "random",
            "--weak-model", "weak/model",
            "--strong-probability", "0.75",
        ])
        assert args.routing == "random"
        assert args.model == "strong/model"
        assert args.weak_model == "weak/model"
        assert args.strong_probability == 0.75

    def test_random_route_dispatches_to_codex_random_launcher(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        mock_single = MagicMock(return_value=0)
        mock_random = MagicMock(return_value=0)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.codex_cli_launcher.launch_codex",
            mock_single,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.codex_cli_launcher."
            "launch_codex_random_routing",
            mock_random,
        )

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex",
            "--model", "strong/model",
            "--routing", "random",
            "--weak-model", "weak/model",
            "--strong-probability", "0.75",
            "--api-key", "sk-test",
        ])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert exc_info.value.code == 0

        assert not mock_single.called
        config = mock_random.call_args.kwargs["config"]
        assert config.strong.model == "strong/model"
        assert config.weak.model == "weak/model"
        assert config.strong_probability == 0.75

    def test_configured_random_route_uses_per_tier_endpoints(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        save_user_config(
            UserConfig(
                providers={
                    "nvidia": ProviderConfig(
                        base_url="https://default.example/v1",
                    ),
                },
                launch={
                    "codex": LaunchConfig(
                        route=LaunchRouteConfig(
                            type="random",
                            model="strong/model",
                            weak_model="weak/model",
                            strong_probability=0.75,
                            endpoints={
                                PRIMARY_TIER: LaunchTierEndpointConfig(
                                    base_url="https://strong.example/v1",
                                ),
                                WEAK_TIER: LaunchTierEndpointConfig(
                                    base_url="https://weak.example/v1",
                                ),
                            },
                        ),
                    ),
                },
            ),
            config_dir=tmp_path,
        )
        save_user_credentials(
            UserCredentials(
                api_keys={"nvidia": "sk-default"},
                launch={
                    "codex": LaunchCredentials(
                        api_keys={
                            PRIMARY_TIER: "sk-strong",
                            WEAK_TIER: "sk-weak",
                        },
                    ),
                },
            ),
            config_dir=tmp_path,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-default", "https://default.example/v1"),
        )
        mock_single = MagicMock(return_value=0)
        mock_random = MagicMock(return_value=0)
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.codex_cli_launcher.launch_codex",
            mock_single,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.codex_cli_launcher."
            "launch_codex_random_routing",
            mock_random,
        )

        parser = _build_parser()
        args = parser.parse_args(["launch", "codex"])
        with pytest.raises(SystemExit) as exc_info:
            args.func(args)
        assert exc_info.value.code == 0

        assert not mock_single.called
        config = mock_random.call_args.kwargs["config"]
        assert config.strong.base_url == "https://strong.example/v1"
        assert config.strong.api_key == "sk-strong"
        assert config.weak.base_url == "https://weak.example/v1"
        assert config.weak.api_key == "sk-weak"

    def test_codex_dry_run_prints_random_route(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setenv("NEMO_SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "nemo_switchyard.foundation.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        mock_single = MagicMock()
        mock_random = MagicMock()
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.codex_cli_launcher.launch_codex",
            mock_single,
        )
        monkeypatch.setattr(
            "nemo_switchyard.foundation.launchers.codex_cli_launcher."
            "launch_codex_random_routing",
            mock_random,
        )

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex",
            "--model", "strong/model",
            "--routing", "random",
            "--weak-model", "weak/model",
            "--dry-run",
            "--api-key", "sk-test",
        ])
        args.func(args)
        out = capsys.readouterr().out

        assert "Switchyard launch dry run: codex" in out
        assert "route: random" in out
        assert "weak model: weak/model" in out
        assert not mock_single.called
        assert not mock_random.called
