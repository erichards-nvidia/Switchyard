# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for YAML route-bundle registry construction."""

import argparse
import sys
from typing import Any

import pytest

import switchyard.cli.switchyard_cli as cli
from switchyard.cli.route_bundle import (
    RouteBundleConfigError,
    build_route_bundle_registry,
)
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard_rust.core import ChatRequest, ChatResponse


@pytest.fixture(autouse=True)
def _stub_model_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catalog discovery is always-on for route bundles; default to an empty
    catalog so unit tests stay hermetic. Tests that assert on hydrated catalog
    entries override this with their own ``monkeypatch.setattr``.
    """
    monkeypatch.setattr(
        "switchyard.cli.route_bundle.fetch_model_ids",
        lambda base_url, api_key: [],
    )


def _random_processor(chain: object) -> Any:
    from switchyard.lib.processors.random_routing_request_processor import (
        RandomRoutingRequestProcessor,
    )

    return next(
        component
        for component in chain.iter_components()
        if isinstance(component, RandomRoutingRequestProcessor)
    )


class _NoopRequestProcessor(RequestProcessor):
    async def process(self, _ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        return request


class _NoopResponseProcessor(ResponseProcessor):
    async def process(self, _ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        return response


def test_random_route_bundle_registers_model_keys_and_applies_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROUTE_BUNDLE_KEY", "sk-default")

    registry = build_route_bundle_registry({
        "defaults": {
            "api_key": "${ROUTE_BUNDLE_KEY}",
            "base_url": "https://example.invalid/v1",
            "format": "openai",
            "timeout": 30,
        },
        "routes": {
            "A": {
                "type": "random-routing",
                "fallback_target_on_evict": "strong",
                "strong": "model-1",
                "weak": {"model": "model-2", "api_key": "sk-weak"},
                "strong_probability": 0.7,
            },
            "B": {
                "type": "random_routing",
                "fallback_target_on_evict": "strong",
                "strong": "model-3",
                "weak": "model-4",
                "strong_probability": 0.2,
            },
        },
    })

    # Unified ordering: YAML route key first, then tier passthroughs.
    # Catalog hydration is always attempted; the stubbed catalog is empty here,
    # so only configured tier models register.
    assert registry.registered_models() == [
        "A",         # A's virtual routing-policy id (YAML key)
        "model-1",   # A's strong tier
        "model-2",   # A's weak tier
        "B",         # B's virtual routing-policy id (YAML key)
        "model-3",   # B's strong tier
        "model-4",   # B's weak tier
    ]

    route_a = _random_processor(registry.lookup_switchyard("A"))
    assert route_a.config.strong.model == "model-1"
    assert route_a.config.strong.api_key == "sk-default"
    assert route_a.config.strong.endpoint.base_url == "https://example.invalid/v1"
    assert route_a.config.weak.model == "model-2"
    assert route_a.config.weak.api_key == "sk-weak"
    assert route_a.config.strong_probability == 0.7

    route_b = _random_processor(registry.lookup_switchyard("B"))
    assert route_b.config.strong.model == "model-3"
    assert route_b.config.weak.model == "model-4"
    assert route_b.config.strong_probability == 0.2


def test_route_bundle_infers_routellm_when_classifier_options_are_present() -> None:
    registry = build_route_bundle_registry({
        "routes": {
            "A": {
                "strong": {"model": "strong-a"},
                "weak": {"model": "weak-a"},
                "threshold": 0.4,
                "router_type": "mf",
                "classifier_model": "shared-classifier",
                "fallback_target_on_evict": "strong",
            },
            "B": {
                "type": "route-llm",
                "strong": {"model": "strong-b"},
                "weak": {"model": "weak-b"},
                "threshold": 0.6,
                "router_type": "mf",
                "classifier_model": "shared-classifier",
                "fallback_target_on_evict": "strong",
            },
        },
    })

    from switchyard.lib.processors.routellm_request_processor import (
        RouteLLMRequestProcessor,
    )

    processors = [
        component
        for model in registry.registered_models()
        for component in registry.lookup_switchyard(model).iter_components()
        if isinstance(component, RouteLLMRequestProcessor)
    ]

    assert len(processors) == 2
    assert processors[0]._cache_key == processors[1]._cache_key


def test_route_bundle_rejects_missing_environment_variable() -> None:
    with pytest.raises(RouteBundleConfigError, match="MISSING_ROUTE_KEY"):
        build_route_bundle_registry({
            "defaults": {"api_key": "${MISSING_ROUTE_KEY}"},
            "routes": {"A": "model-a"},
        })


@pytest.mark.parametrize(
    ("route", "match"),
    [
        ({"modle": "gpt-4o"}, "recognizable route shape"),
        ({"type": "model", "modle": "gpt-4o"}, "modle"),
        (
            {
                "type": "random-routing",
                "fallback_target_on_evict": "strong",
                "strong": "model-1",
                "weak": "model-2",
                "strong_probablity": 0.9,
            },
            "strong_probablity",
        ),
        ({"type": "passthrough", "model": "gpt-4o"}, "model"),
        ({"type": "model", "target": {"modle": "gpt-4o"}}, "modle"),
    ],
)
def test_route_bundle_rejects_unknown_route_keys(
    route: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(RouteBundleConfigError, match=match):
        build_route_bundle_registry({"routes": {"bad": route}})


def test_empty_route_mapping_registers_noop() -> None:
    registry = build_route_bundle_registry({"routes": {"noop": {}}})

    assert registry.registered_models() == ["noop"]
    assert registry.registered_model_entries()[0]["switchyard"]["recipe"] == "noop"


def test_random_routing_hydrates_tier_and_catalog_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A random_routing route always mirrors launcher catalog hydration.

    Registers each configured tier model + each tier's catalog model + the
    virtual routing-policy id (the route's YAML key). One YAML route expands
    into the same N+1 shape ``build_random_routing_registry`` produces for the
    Claude/Codex launchers.
    """
    monkeypatch.setattr(
        "switchyard.cli.route_bundle.fetch_model_ids",
        lambda base_url, api_key: (
            ["catalog/extra"]
            if base_url == "https://primary.example/v1"
            else ["catalog/weak-extra"]
        ),
    )

    registry = build_route_bundle_registry({
        "routes": {
            "switchyard-route": {
                "type": "random_routing",
                "fallback_target_on_evict": "strong",
                "strong": {
                    "model": "strong/model",
                    "api_key": "k-strong",
                    "base_url": "https://primary.example/v1",
                },
                "weak": {
                    "model": "weak/model",
                    "api_key": "k-weak",
                    "base_url": "https://weak.example/v1",
                },
                "strong_probability": 0.4,
            },
        },
    })

    # Unified ordering: YAML route key first, tier passthroughs + catalog after.
    assert registry.registered_models() == [
        "switchyard-route",
        "strong/model",
        "weak/model",
        "catalog/extra",
        "catalog/weak-extra",
    ]
    assert registry.default_model() == "switchyard-route"


def test_model_route_aliases_under_route_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``model`` route is a pure alias — no catalog discovery.

    It registers only under the route's YAML key (the friendly alias); the
    upstream ``target.model`` is what the backend calls, not a separate
    registry entry, and no catalog is hydrated even if the upstream has one.
    """
    monkeypatch.setattr(
        "switchyard.cli.route_bundle.fetch_model_ids",
        lambda base_url, api_key: ["catalog/a", "catalog/b"],
    )

    registry = build_route_bundle_registry({
        "routes": {
            "configured-route": {
                "type": "model",
                "target": {
                    "model": "primary/model",
                    "api_key": "k",
                    "base_url": "https://primary.example/v1",
                },
            },
        },
    })

    # Only the alias key registers — no `primary/model`, no catalog entries.
    assert registry.registered_models() == ["configured-route"]
    assert registry.default_model() == "configured-route"


def test_passthrough_route_hydrates_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``passthrough`` route hydrates the catalog under the route id.

    The route's YAML key becomes the tier's configured model name (passthrough
    routes don't take an explicit target); catalog entries register alongside.
    """
    monkeypatch.setattr(
        "switchyard.cli.route_bundle.fetch_model_ids",
        lambda base_url, api_key: ["catalog/x", "catalog/y"],
    )

    registry = build_route_bundle_registry({
        "routes": {
            "openai-passthrough": {
                "type": "passthrough",
                "api_key": "k",
                "base_url": "https://example/v1",
            },
        },
    })

    assert registry.registered_models() == [
        "openai-passthrough",
        "catalog/x",
        "catalog/y",
    ]
    assert registry.default_model() == "openai-passthrough"


def test_passthrough_route_preserves_warning_when_catalog_fetch_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_catalog(_base_url: str, _api_key: str) -> list[str]:
        raise RuntimeError("catalog timed out")

    monkeypatch.setattr(
        "switchyard.cli.route_bundle.fetch_model_ids",
        fail_catalog,
    )

    registry = build_route_bundle_registry({
        "routes": {
            "configured-route": {
                "type": "passthrough",
                "api_key": "k",
                "base_url": "https://primary.example/v1",
            },
        },
    })

    assert registry.registered_models() == ["configured-route"]
    assert registry.default_model() == "configured-route"
    assert registry.model_listing_warnings() == [
        "Model discovery failed for https://primary.example/v1: catalog timed out"
    ]


def test_random_routing_with_empty_catalog_registers_only_tier_passthroughs() -> None:
    """When discovery yields an empty catalog, only tier passthroughs register.

    Matches the launcher's contract: client model pickers always see strong/
    weak as direct overrides for the random-routing default, even when the
    upstream ``/v1/models`` catalog is empty or unreachable.
    """
    registry = build_route_bundle_registry({
        "routes": {
            "switchyard-route": {
                "type": "random_routing",
                "fallback_target_on_evict": "strong",
                "strong": {
                    "model": "strong/model",
                    "api_key": "k-strong",
                    "base_url": "https://primary.example/v1",
                },
                "weak": {
                    "model": "weak/model",
                    "api_key": "k-weak",
                    "base_url": "https://weak.example/v1",
                },
            },
        },
    })

    # Unified ordering: YAML route key first, then tier passthroughs.
    # No catalog entries (empty catalog).
    assert registry.registered_models() == [
        "switchyard-route",
        "strong/model",
        "weak/model",
    ]
    assert registry.default_model() == "switchyard-route"


def test_route_bundle_threads_extra_processors_through_routes() -> None:
    request_processor = _NoopRequestProcessor()
    response_processor = _NoopResponseProcessor()

    registry = build_route_bundle_registry(
        {"routes": {"noop": {"type": "noop"}}},
        pre_routing_request_processors=[request_processor],
        extra_response_processors=[response_processor],
    )

    components = registry.lookup_switchyard("noop").iter_components()
    assert request_processor in components
    assert response_processor in components


def test_serve_subcommand_hands_registry_to_server(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import switchyard.cli.switchyard_cli as cli

    yaml_path = tmp_path / "routes.yaml"
    yaml_path.write_text("routes:\n  noop:\n    type: noop\n")
    captured: dict[str, Any] = {}

    def _fake_serve(args: Any, switchyard: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["switchyard"] = switchyard
        captured["kwargs"] = kwargs

    monkeypatch.setattr(cli, "build_and_serve", _fake_serve)

    args = cli._build_parser().parse_args([
        "--routing-profiles",
        str(yaml_path),
        "serve",
        "--port",
        "4555",
    ])
    args.func(args)

    assert isinstance(captured["switchyard"], MiddlewareRegistry)
    assert captured["switchyard"].registered_models() == ["noop"]
    assert captured["args"].port == 4555
    assert captured["kwargs"] == {"inbound_default": "both"}


def test_serve_config_delegates_to_rust_profile_server(
    mocker: Any,
    tmp_path,
) -> None:
    import switchyard.cli.switchyard_cli as cli
    import switchyard_rust.server as rust_server

    config_path = tmp_path / "profiles.yaml"
    config_path.write_text("profiles:\n  bench:\n    type: noop\n")
    captured: dict[str, Any] = {}

    def _fake_run_profile_server(
        config_path: str,
        host: str = "127.0.0.1",
        port: int = 4000,
        backlog: int = 65_535,
        dry_run: bool = False,
    ) -> None:
        captured["config_path"] = config_path
        captured["host"] = host
        captured["port"] = port
        captured["backlog"] = backlog
        captured["dry_run"] = dry_run

    mocker.patch.object(
        rust_server,
        "run_profile_server",
        side_effect=_fake_run_profile_server,
    )

    def _fail_build_and_serve(
        args: argparse.Namespace,
        switchyard: object,
        *,
        inbound_default: str = "openai",
        disable_backend_streaming: bool = False,
    ) -> None:
        _ = (args, switchyard, inbound_default, disable_backend_streaming)
        pytest.fail("route-bundle server should not run")

    mocker.patch.object(
        cli,
        "build_and_serve",
        side_effect=_fail_build_and_serve,
    )

    args = cli._build_parser().parse_args([
        "serve",
        "--config",
        str(config_path),
        "--host",
        "127.0.0.1",
        "--port",
        "4555",
    ])
    args.func(args)

    assert captured == {
        "config_path": str(config_path),
        "host": "127.0.0.1",
        "port": 4555,
        "backlog": 65_535,
        "dry_run": False,
    }


def test_serve_config_and_routing_profiles_are_mutually_exclusive(
    tmp_path,
) -> None:
    config_path = tmp_path / "profiles.yaml"
    routes_path = tmp_path / "routes.yaml"
    config_path.write_text("profiles:\n  bench:\n    type: noop\n")
    routes_path.write_text("routes:\n  bench:\n    type: noop\n")

    args = cli._build_parser().parse_args([
        "--routing-profiles",
        str(routes_path),
        "serve",
        "--config",
        str(config_path),
    ])

    with pytest.raises(SystemExit, match="cannot be combined"):
        args.func(args)


@pytest.mark.parametrize(
    "serve_args, match",
    [
        (["--reload"], "--reload"),
        (["--workers", "2"], "--workers"),
        (["--inbound", "openai"], "--inbound"),
        (["--inbound", "both"], "--inbound"),
        (["--intake-enabled"], "Intake"),
    ],
)
def test_serve_config_rejects_python_only_options(
    tmp_path,
    serve_args: list[str],
    match: str,
) -> None:
    config_path = tmp_path / "profiles.yaml"
    config_path.write_text("profiles:\n  bench:\n    type: noop\n")
    args = cli._build_parser().parse_args([
        "serve",
        "--config",
        str(config_path),
        *serve_args,
    ])

    with pytest.raises(SystemExit, match=match):
        args.func(args)


def test_main_reports_route_bundle_config_error_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    yaml_path = tmp_path / "unknown-key.yaml"
    yaml_path.write_text(
        "routes:\n"
        "  r:\n"
        "    type: model\n"
        "    target: x\n"
        "    bogus_key: 1\n"
    )
    monkeypatch.setattr(
        sys, "argv", ["switchyard", "--routing-profiles", str(yaml_path), "serve"]
    )

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    # A clean one-line diagnostic, not a raw traceback, and a non-zero exit.
    assert excinfo.value.code == (
        "error: invalid route bundle: unknown key(s) for route 'r': bogus_key"
    )


def test_serve_subcommand_enables_intake_from_cli_args(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import switchyard.cli.switchyard_cli as cli
    from switchyard.lib.processors import (
        IntakeRequestProcessor,
        IntakeResponseProcessor,
    )

    yaml_path = tmp_path / "routes.yaml"
    yaml_path.write_text(
        "routes:\n"
        "  noop:\n"
        "    type: noop\n"
    )
    captured: dict[str, Any] = {}

    def _fake_serve(args: Any, switchyard: object, **kwargs: object) -> None:
        captured["switchyard"] = switchyard

    monkeypatch.setattr(cli, "build_and_serve", _fake_serve)

    args = cli._build_parser().parse_args([
        "--routing-profiles",
        str(yaml_path),
        "serve",
        "--intake-enabled",
        "--intake-base-url",
        "https://intake.example.test",
        "--intake-api-key",
        "sk-intake",
        "--port",
        "4555",
    ])
    args.func(args)

    components = captured["switchyard"].lookup_switchyard("noop").iter_components()
    assert any(isinstance(component, IntakeRequestProcessor) for component in components)
    assert any(isinstance(component, IntakeResponseProcessor) for component in components)


class TestDeterministicRouteType:
    """`type: deterministic` wires the LLM-classifier chain via YAML."""

    def _bundle(self) -> dict:
        return {
            "routes": {
                "myrouter/llm-classifier": {
                    "type": "deterministic",
                "fallback_target_on_evict": "strong",
                    "profile": "general",
                    "classifier": {
                        "model": "nvidia/nv-classifier",
                        "api_key": "sk-classifier",
                        "base_url": "https://classifier.invalid/v1",
                        "timeout_secs": 30.0,
                        "min_confidence": 0.6,
                        "fail_open": True,
                        "recent_turn_window": 4,
                    },
                    "strong": {
                        "model": "openai/gpt-5.2",
                        "api_key": "sk-strong",
                        "base_url": "https://strong.invalid/v1",
                    },
                    "weak": {
                        "model": "nvidia/nemotron-3-super",
                        "api_key": "sk-weak",
                        "base_url": "https://weak.invalid/v1",
                    },
                },
            },
        }

    def test_registers_route_key_and_tier_passthroughs(self):
        from switchyard.cli.route_bundle import build_route_bundle_registry
        registry = build_route_bundle_registry(self._bundle())
        # Unified ordering: route key first as the deterministic virtual id,
        # tier models registered as direct passthroughs after. The classifier
        # tier is internal-only and never registered.
        assert registry.registered_models() == [
            "myrouter/llm-classifier",
            "openai/gpt-5.2",
            "nvidia/nemotron-3-super",
        ]

    def test_anthropic_tier_is_cache_wrapped(self):
        """An Anthropic-format tier is wrapped for prompt caching via the YAML
        serve path, so an OpenAI-origin harness (Codex) routed onto a Claude
        tier still gets ``cache_control`` breakpoints injected. OpenAI tiers
        stay bare. Distinct from the DeterministicRoutingFactory path.
        """
        from switchyard.cli.route_bundle import build_route_bundle_registry
        from switchyard.lib.backends.anthropic_cache_breakpoint_backend import (
            AnthropicCacheBreakpointBackend,
        )
        from switchyard.lib.backends.deterministic_routing_llm_backend import (
            DeterministicRoutingLLMBackend,
        )
        bundle = self._bundle()
        # Weak tier = Claude on Anthropic format (explicit -> no AUTO probe).
        bundle["routes"]["myrouter/llm-classifier"]["weak"] = {
            "model": "aws/anthropic/bedrock-claude-opus-4-7",
            "api_key": "sk-weak",
            "base_url": "https://weak.invalid/v1",
            "format": "anthropic",
        }
        registry = build_route_bundle_registry(bundle)
        switchyard = registry.lookup_switchyard("myrouter/llm-classifier")
        backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, DeterministicRoutingLLMBackend)
        )
        assert isinstance(
            backend._backends["weak"], AnthropicCacheBreakpointBackend,
        )
        # Strong tier is OpenAI-format -> not wrapped.
        assert not isinstance(
            backend._backends["strong"], AnthropicCacheBreakpointBackend,
        )

    def test_rejects_missing_classifier_block(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        del bundle["routes"]["myrouter/llm-classifier"]["classifier"]
        with pytest.raises(RouteBundleConfigError) as exc:
            build_route_bundle_registry(bundle)
        assert "classifier" in str(exc.value)

    def test_rejects_unknown_profile(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        bundle["routes"]["myrouter/llm-classifier"]["profile"] = "no_such_profile"
        with pytest.raises(RouteBundleConfigError) as exc:
            build_route_bundle_registry(bundle)
        assert "profile" in str(exc.value).lower()

    def test_accepts_coding_agent_and_openclaw_profiles(self):
        from switchyard.cli.route_bundle import build_route_bundle_registry
        for profile in ("coding_agent", "openclaw"):
            bundle = self._bundle()
            bundle["routes"]["myrouter/llm-classifier"]["profile"] = profile
            registry = build_route_bundle_registry(bundle)
            assert "myrouter/llm-classifier" in registry.registered_models()

    def test_tier_timeout_null_disables_default_timeout(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        import switchyard.cli.route_bundle as route_bundle

        captured_timeouts = []

        def fake_apply_default_tier_timeout(target, timeout_s):
            captured_timeouts.append((target.id, timeout_s))
            return target

        monkeypatch.setattr(
            route_bundle,
            "_apply_default_tier_timeout",
            fake_apply_default_tier_timeout,
        )
        bundle = self._bundle()
        bundle["routes"]["myrouter/llm-classifier"]["tier_timeout_s"] = None

        build_route_bundle_registry(bundle)

        assert captured_timeouts == [("strong", None), ("weak", None)]

    def test_weak_tier_on_own_endpoint_registers(self):
        """Weak tier can point at a self-hosted endpoint (e.g. local vLLM).

        Guards the GETTING_STARTED "serving the weak tier from your own
        endpoint" example: a per-tier ``base_url`` overrides ``defaults`` so
        weak-classified turns hit a model the user hosts, while strong and
        classifier stay on the shared endpoint. The weak model id registers as
        a direct passthrough.
        """
        from switchyard.cli.route_bundle import build_route_bundle_registry
        registry = build_route_bundle_registry({
            "defaults": {
                "api_key": "sk-default",
                "base_url": "https://inference-api.nvidia.com/v1",
                "format": "openai",
            },
            "routes": {
                "local-weak": {
                    "type": "deterministic",
                    "profile": "coding_agent",
                    "fallback_target_on_evict": "strong",
                    "strong": {"model": "aws/anthropic/bedrock-claude-opus-4-7"},
                    "weak": {
                        "model": "my-rl-qwen",
                        "base_url": "http://localhost:8000/v1",
                        "api_key": "dummy",
                    },
                    "classifier": {
                        "model": "nvidia/deepseek-ai/deepseek-v4-flash",
                        "api_key": "sk-default",
                        "base_url": "https://inference-api.nvidia.com/v1",
                    },
                },
            },
        })
        assert registry.registered_models() == [
            "local-weak",
            "aws/anthropic/bedrock-claude-opus-4-7",
            "my-rl-qwen",
        ]

    def test_classifier_inherits_route_defaults(self):
        from switchyard.cli.route_bundle import build_route_bundle_registry
        from switchyard.lib.processors.llm_classifier import (
            LLMClassifierRequestProcessor,
        )

        registry = build_route_bundle_registry({
            "defaults": {
                "api_key": "sk-default",
                "base_url": "https://default.invalid/v1",
                "format": "openai",
                "timeout": 12.0,
            },
            "routes": {
                "defaults/classifier": {
                    "type": "deterministic",
                    "profile": "coding_agent",
                    "fallback_target_on_evict": "strong",
                    "strong": {"id": "strong", "model": "strong/model"},
                    "weak": {"id": "weak", "model": "weak/model"},
                    "classifier": {"model": "classifier/model"},
                },
            },
        })
        switchyard = registry.lookup_switchyard("defaults/classifier")
        classifier = next(
            c for c in switchyard.iter_components()
            if isinstance(c, LLMClassifierRequestProcessor)
        )

        assert classifier._config.api_key == "sk-default"
        assert classifier._config.base_url == "https://default.invalid/v1"
        assert classifier._config.timeout_s == 12.0

    def test_rejects_unknown_classifier_key(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        bundle["routes"]["myrouter/llm-classifier"]["classifier"]["bogus"] = 1
        with pytest.raises(RouteBundleConfigError) as exc:
            build_route_bundle_registry(bundle)
        assert "bogus" in str(exc.value)

    def _classifier_disable_reasoning(self, classifier_model: str) -> bool:
        from switchyard.cli.route_bundle import build_route_bundle_registry
        from switchyard.lib.processors.llm_classifier import (
            LLMClassifierRequestProcessor,
        )
        bundle = self._bundle()
        bundle["routes"]["myrouter/llm-classifier"]["classifier"]["model"] = classifier_model
        registry = build_route_bundle_registry(bundle)
        switchyard = registry.lookup_switchyard("myrouter/llm-classifier")
        classifier = next(
            c for c in switchyard.iter_components()
            if isinstance(c, LLMClassifierRequestProcessor)
        )
        return classifier._config.disable_reasoning

    def test_bedrock_claude_classifier_disables_reasoning(self):
        assert self._classifier_disable_reasoning(
            "aws/anthropic/bedrock-claude-sonnet-4-6",
        ) is False

    def test_deepseek_classifier_keeps_reasoning_disabled(self):
        assert self._classifier_disable_reasoning(
            "nvidia/deepseek-ai/deepseek-v4-flash",
        ) is True


class TestCascadeRouteType:
    """`type: cascade` wires the cascade-routing chain via YAML."""

    def _bundle(self) -> dict:
        return {
            "routes": {
                "myrouter/cascade": {
                    "type": "cascade",
                    "picker": "cascade_strong_default",
                    "strong": {
                        "id": "strong",
                        "model": "anthropic/claude-opus-4-7",
                        "api_key": "sk-strong",
                        "base_url": "https://strong.invalid/v1",
                        "format": "anthropic",
                    },
                    "weak": {
                        "id": "weak",
                        "model": "nvidia/nemotron-3-super",
                        "api_key": "sk-weak",
                        "base_url": "https://weak.invalid/v1",
                        "format": "openai",
                    },
                    "confidence_threshold": 0.7,
                    "fallback_target_on_evict": "strong",
                },
            },
        }

    def test_registers_route_key_and_tier_passthroughs(self):
        from switchyard.cli.route_bundle import build_route_bundle_registry
        registry = build_route_bundle_registry(self._bundle())
        # Unified ordering: route key first as the cascade virtual id,
        # tier models registered as direct passthroughs after.
        assert registry.registered_models() == [
            "myrouter/cascade",
            "anthropic/claude-opus-4-7",
            "nvidia/nemotron-3-super",
        ]

    def test_rejects_missing_strong(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        del bundle["routes"]["myrouter/cascade"]["strong"]
        with pytest.raises(RouteBundleConfigError) as exc:
            build_route_bundle_registry(bundle)
        assert "strong" in str(exc.value)

    def test_rejects_missing_weak(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        del bundle["routes"]["myrouter/cascade"]["weak"]
        with pytest.raises(RouteBundleConfigError) as exc:
            build_route_bundle_registry(bundle)
        assert "weak" in str(exc.value)

    def test_rejects_unknown_picker(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        bundle["routes"]["myrouter/cascade"]["picker"] = "no-such-picker"
        with pytest.raises((RouteBundleConfigError, ValueError)) as exc:
            build_route_bundle_registry(bundle)
        assert "picker" in str(exc.value).lower()

    def test_rejects_missing_fallback_target_on_evict(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        del bundle["routes"]["myrouter/cascade"]["fallback_target_on_evict"]
        # Pydantic ValidationError extends ValueError; route_bundle does not
        # additionally wrap it for missing-field cases.
        with pytest.raises((RouteBundleConfigError, ValueError)) as exc:
            build_route_bundle_registry(bundle)
        assert "fallback_target_on_evict" in str(exc.value)

    def test_rejects_fallback_target_id_not_matching(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        bundle["routes"]["myrouter/cascade"]["fallback_target_on_evict"] = "nope"
        with pytest.raises((RouteBundleConfigError, ValueError)) as exc:
            build_route_bundle_registry(bundle)
        assert "fallback_target_on_evict" in str(exc.value)

    def test_rejects_unknown_route_key(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        bundle["routes"]["myrouter/cascade"]["bogus_field"] = 1
        with pytest.raises(RouteBundleConfigError) as exc:
            build_route_bundle_registry(bundle)
        assert "bogus_field" in str(exc.value)

    def test_accepts_both_pickers(self):
        from switchyard.cli.route_bundle import build_route_bundle_registry
        for picker in ("cascade_strong_default", "cascade_weak_default"):
            bundle = self._bundle()
            bundle["routes"]["myrouter/cascade"]["picker"] = picker
            registry = build_route_bundle_registry(bundle)
            assert "myrouter/cascade" in registry.registered_models()

    def test_rejects_removed_legacy_knobs(self):
        from switchyard.cli.route_bundle import (
            RouteBundleConfigError,
            build_route_bundle_registry,
        )
        bundle = self._bundle()
        bundle["routes"]["myrouter/cascade"]["escalate_at"] = 0.5
        with pytest.raises(RouteBundleConfigError) as exc:
            build_route_bundle_registry(bundle)
        assert "escalate_at" in str(exc.value)

    def test_classifier_block_is_optional(self):
        from switchyard.cli.route_bundle import build_route_bundle_registry
        bundle = self._bundle()
        bundle["routes"]["myrouter/cascade"]["classifier"] = {
            "model": "nvidia/deepseek-ai/deepseek-v4-flash",
            "api_key": "sk-classifier",
            "base_url": "https://classifier.invalid/v1",
        }
        registry = build_route_bundle_registry(bundle)
        assert "myrouter/cascade" in registry.registered_models()

    def test_signal_recent_window_accepted(self):
        from switchyard.cli.route_bundle import build_route_bundle_registry
        bundle = self._bundle()
        bundle["routes"]["myrouter/cascade"]["signal_recent_window"] = 5
        registry = build_route_bundle_registry(bundle)
        assert "myrouter/cascade" in registry.registered_models()

    def test_classifier_inherits_route_defaults(self):
        from switchyard.cli.route_bundle import build_route_bundle_registry
        from switchyard.lib.processors.cascade import TierClassifier
        from switchyard.lib.processors.cascade_request_processor import (
            CascadeRequestProcessor,
        )

        registry = build_route_bundle_registry({
            "defaults": {
                "api_key": "sk-default",
                "base_url": "https://default.invalid/v1",
                "format": "openai",
                "timeout": 12.0,
            },
            "routes": {
                "defaults/cascade": {
                    "type": "cascade",
                    "picker": "cascade_strong_default",
                    "fallback_target_on_evict": "strong",
                    "strong": {"id": "strong", "model": "strong/model"},
                    "weak": {"id": "weak", "model": "weak/model"},
                    "classifier": {"model": "classifier/model"},
                },
            },
        })
        switchyard = registry.lookup_switchyard("defaults/cascade")
        processor = next(
            c for c in switchyard.iter_components()
            if isinstance(c, CascadeRequestProcessor)
        )
        classifier = processor._picker.keywords["classifier"]

        assert isinstance(classifier, TierClassifier)
        assert classifier._api_key == "sk-default"
        assert classifier._recent_turn_window == 3


class TestPlanExecuteRouteType:
    """`type: plan_execute` wires the strong-planner / weak-executor chain via YAML."""

    def _bundle(self) -> dict:
        return {
            "routes": {
                "myrouter/plan-execute": {
                    "type": "plan_execute",
                    "cadence_n": 3,
                    "planner": {
                        "model": "azure/anthropic/claude-opus-4-6",
                        "api_key": "sk-planner",
                        "base_url": "https://planner.invalid/v1",
                    },
                    "executor": {
                        "model": "nvidia/nvidia/nemotron-3-super-v3",
                        "api_key": "sk-executor",
                        "base_url": "https://executor.invalid/v1",
                    },
                },
            },
        }

    def test_registers_under_route_key(self):
        registry = build_route_bundle_registry(self._bundle())
        assert registry.registered_models() == ["myrouter/plan-execute"]

    def test_metadata_records_plan_execute_recipe(self):
        registry = build_route_bundle_registry(self._bundle())
        _, _, metadata = next(iter(registry.items()))
        assert metadata["switchyard"]["recipe"] == "plan_execute"

    def test_plan_alias_registers_plan_execute_route(self):
        bundle = self._bundle()
        bundle["routes"]["myrouter/plan-execute"]["type"] = "plan"
        registry = build_route_bundle_registry(bundle)
        _, _, metadata = next(iter(registry.items()))
        assert metadata["switchyard"]["recipe"] == "plan_execute"

    def test_tiers_default_to_shipping_preset(self):
        # A minimal route (no planner/executor) reproduces the retired
        # --plan-execute flag: tiers fall back to the coding-agent preset.
        bundle = {
            "defaults": {"api_key": "sk-x", "base_url": "https://x.invalid/v1"},
            "routes": {"router/pe": {"type": "plan_execute"}},
        }
        registry = build_route_bundle_registry(bundle)
        assert registry.registered_models() == ["router/pe"]

    def test_rejects_unknown_route_key(self):
        bundle = self._bundle()
        bundle["routes"]["myrouter/plan-execute"]["bogus_field"] = 1
        with pytest.raises(RouteBundleConfigError) as exc:
            build_route_bundle_registry(bundle)
        assert "bogus_field" in str(exc.value)

    def test_rejects_invalid_cadence(self):
        bundle = self._bundle()
        bundle["routes"]["myrouter/plan-execute"]["cadence_n"] = 0
        with pytest.raises((RouteBundleConfigError, ValueError)):
            build_route_bundle_registry(bundle)

    def test_string_tier_shorthand_accepted(self):
        bundle = self._bundle()
        bundle["routes"]["myrouter/plan-execute"]["executor"] = "nvidia/nvidia/nemotron-3-super-v3"
        registry = build_route_bundle_registry(bundle)
        assert "myrouter/plan-execute" in registry.registered_models()

    def test_enable_stats_false_disables_stats_processors(self):
        from switchyard.lib.processors.stats_request_processor import (
            StatsRequestProcessor,
        )
        from switchyard.lib.processors.stats_response_processor_accumulator import (
            StatsResponseProcessor,
        )

        bundle = self._bundle()
        bundle["routes"]["myrouter/plan-execute"]["enable_stats"] = False
        registry = build_route_bundle_registry(bundle)
        components = list(registry.iter_components())
        assert not any(isinstance(c, StatsRequestProcessor) for c in components)
        assert not any(isinstance(c, StatsResponseProcessor) for c in components)


def test_cascade_route_hydrates_tier_catalogs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``type: cascade`` registers each tier's catalog alongside the
    routing-policy chain — strong/weak as direct passthroughs, plus the
    route's YAML key as the cascade virtual id.

    The classifier tier (when present) is intentionally NOT discovered — it's
    an internal-only LLM call, not a user-facing target.
    """
    monkeypatch.setattr(
        "switchyard.cli.route_bundle.fetch_model_ids",
        lambda base_url, api_key: (
            ["catalog/strong-extra"]
            if base_url == "https://primary.example/v1"
            else ["catalog/weak-extra"]
        ),
    )

    registry = build_route_bundle_registry({
        "routes": {
            "opus-ds-cascade": {
                "type": "cascade",
                "picker": "cascade_strong_default",
                "fallback_target_on_evict": "strong",
                "strong": {
                    "id": "strong",
                    "model": "strong/model",
                    "api_key": "k-strong",
                    "base_url": "https://primary.example/v1",
                },
                "weak": {
                    "id": "weak",
                    "model": "weak/model",
                    "api_key": "k-weak",
                    "base_url": "https://weak.example/v1",
                },
            },
        },
    })

    # Unified ordering: cascade virtual id first, then tier models + catalog.
    # The classifier tier is absent here AND would be skipped even if present.
    assert registry.registered_models() == [
        "opus-ds-cascade",
        "strong/model",
        "weak/model",
        "catalog/strong-extra",
        "catalog/weak-extra",
    ]


def test_deterministic_route_hydrates_tier_catalogs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``type: deterministic`` — same catalog-hydration shape as cascade,
    with the classifier tier intentionally skipped."""
    monkeypatch.setattr(
        "switchyard.cli.route_bundle.fetch_model_ids",
        lambda base_url, api_key: (
            ["catalog/strong-extra"]
            if base_url == "https://primary.example/v1"
            else ["catalog/weak-extra"]
        ),
    )

    registry = build_route_bundle_registry({
        "routes": {
            "opus-ds-classifier": {
                "type": "deterministic",
                "profile": "coding_agent",
                "fallback_target_on_evict": "strong",
                "classifier": {
                    "model": "classifier/model",
                    "api_key": "k-classifier",
                    "base_url": "https://classifier.example/v1",
                },
                "strong": {
                    "id": "strong",
                    "model": "strong/model",
                    "api_key": "k-strong",
                    "base_url": "https://primary.example/v1",
                },
                "weak": {
                    "id": "weak",
                    "model": "weak/model",
                    "api_key": "k-weak",
                    "base_url": "https://weak.example/v1",
                },
            },
        },
    })

    # Unified ordering: virtual id first, then tier models + catalog.
    # Classifier's `classifier/model` and its catalog are not in the list:
    # discovery skips internal-only tiers.
    assert registry.registered_models() == [
        "opus-ds-classifier",
        "strong/model",
        "weak/model",
        "catalog/strong-extra",
        "catalog/weak-extra",
    ]
