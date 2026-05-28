# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-command `claude` + V2 proxy supervisor.

Implements two UXes on top of a single chain-agnostic runner:

* ``switchyard launch claude --model <name>`` — single-model
  passthrough.  Spin up an in-process V2 passthrough proxy on a free
  local port, probe the backend for native ``POST /v1/messages``
  support, build the matching chain
  (:class:`AnthropicNativeBackend` or :class:`OpenAiNativeBackend`
  with translation), then spawn ``claude`` against the proxy.
* ``switchyard launch claude --preset <id>`` — weighted-coin
  random routing across the preset's strong / weak tiers.  Same
  supervisor loop, different chain: a
  :class:`RandomRoutingRequestProcessor` picks a tier per request and
  the :class:`MultiLlmBackend` dispatches to that tier, while
  ``ANTHROPIC_MODEL`` is pinned to a Switchyard virtual model that
  represents the strong / weak pair.

In both modes ``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_AUTH_TOKEN`` /
``ANTHROPIC_MODEL`` are preset (ollama convention) so Claude Code
talks to the proxy without going through its own auth setup wizard.
When ``claude`` exits (or Ctrl-C), the proxy is torn down cleanly.

Routing mode is auto-selected at startup by the generic
:class:`LlmTarget` recipe: Anthropic-looking models probe for native
``POST /v1/messages`` support, otherwise the chain falls back to
:class:`OpenAiNativeBackend` with the existing Anthropic ↔ OpenAI Chat
translation.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import uvicorn

from switchyard.cli.launchers.launch_intake_config import (
    build_intake_processors,
    print_intake_warning,
)
from switchyard.cli.launchers.launcher_runtime import (
    configure_debug_file_logging,
    find_free_port,
    print_ready_banner,
    print_startup_failure,
    silence_launch_loggers,
    spawn_proxy_thread,
    stdin_is_tty,
    suppress_uvicorn_stream_handlers,
    wait_for_proxy_ready,
)
from switchyard.cli.launchers.live_stats_footer import (
    CLASSIFIER_BREAKDOWN_ROWS,
    TIER_BREAKDOWN_ROWS,
    LiveStatsFooter,
)
from switchyard.cli.launchers.proxy_health_monitor import ProxyHealthMonitor
from switchyard.cli.route_bundle import (
    load_route_bundle_registry,
)
from switchyard.lib.backends.llm_target import (
    BackendFormat,
    LlmTarget,
)
from switchyard.lib.middleware_registry import SwitchyardApp
from switchyard.lib.processors.model_rewrite_request_processor import (
    ModelRewriteRequestProcessor,
)
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import Switchyard
from switchyard.server.shell_tui import ShellTUI

if TYPE_CHECKING:
    from switchyard.cli.launchers.launch_intake_config import LaunchIntakeConfig
    from switchyard.lib.factories.deterministic_routing import (
        DeterministicRoutingConfig,
    )
    from switchyard.lib.factories.plan_execute import PlanExecuteConfig
    from switchyard.lib.roles import RequestProcessor, ResponseProcessor

logger = logging.getLogger(__name__)

_READY_TIMEOUT_S = 10.0
_SHUTDOWN_JOIN_S = 3.0
_EXIT_BINARY_NOT_FOUND = 127
_EXIT_SIGINT = 130


def _quiet_launch_loggers() -> None:
    """Keep dependency chatter out of Claude Code's terminal UI."""
    silence_launch_loggers(local_logger=logger)


_ModelRewriteRequestProcessor = ModelRewriteRequestProcessor
_find_free_port = find_free_port


def _find_claude_binary() -> str | None:
    """Locate the ``claude`` executable.

    Checks ``$PATH`` first, then falls back to the two paths Claude
    Code's installer writes to (``~/.claude/local/claude`` for the
    official installer, ``~/.local/bin/claude`` for alternative layouts).
    """
    path_hit = shutil.which("claude")
    if path_hit:
        return path_hit
    for candidate in (
        Path.home() / ".claude" / "local" / "claude",
        Path.home() / ".local" / "bin" / "claude",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _wait_ready(port: int, timeout_s: float = _READY_TIMEOUT_S) -> bool:
    """Probe ``GET /health`` until HTTP 200 or timeout."""
    return wait_for_proxy_ready(port, timeout_s=timeout_s)


def _build_claude_switchyard(
    *,
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    stats: StatsAccumulator,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> Switchyard:
    """Build Claude's single-tier chain through the generic tier recipe."""
    return SwitchyardRecipes.llm_target_recipe(
        LlmTarget(
            id="default",
            model=model,
            format=BackendFormat.AUTO,
            api_key=api_key,
            base_url=base_url,
            timeout_secs=timeout,
        ),
        stats_accumulator=stats,
        extra_request_processors=extra_request_processors,
        extra_response_processors=extra_response_processors,
    )


def _spawn_proxy_thread(
    switchyard: SwitchyardApp, port: int,
) -> tuple[uvicorn.Server, threading.Thread]:
    """Run uvicorn in a background daemon thread, return (server, thread)."""
    return spawn_proxy_thread(
        switchyard, port, thread_name="launch-claude-proxy",
    )


def _format_anthropic_custom_headers(headers: dict[str, str]) -> str:
    """Encode header dict as Claude Code's ``ANTHROPIC_CUSTOM_HEADERS`` value."""
    return "\n".join(f"{name}: {value}" for name, value in headers.items())


def _claude_env(
    port: int,
    model: str,
    *,
    intake: LaunchIntakeConfig | None = None,
    custom_model_name: str | None = None,
    custom_model_description: str | None = None,
    custom_model_supported_capabilities: str | None = None,
) -> dict[str, str]:
    """Build the env-var overrides that route Claude Code through our proxy.

    Matches the ollama convention for routing Claude Code to a custom
    endpoint, plus ``ANTHROPIC_MODEL`` from V1's ``run_claude_trace.sh``
    for display-layer correctness:

    * ``ANTHROPIC_BASE_URL`` — our proxy URL.
    * ``ANTHROPIC_AUTH_TOKEN`` — tells Claude Code that auth is handled
      externally, so it skips the Console-OAuth flow and the
      provider-setup wizard (Bedrock / Foundry / Vertex). The value
      itself is opaque to claude — it's forwarded as the ``x-api-key``
      header, which Switchyard ignores (the real upstream credential is
      injected by ``OpenAiNativeBackend`` at call time).
    * ``ANTHROPIC_API_KEY=""`` — suppress the "Auth conflict: using
      ANTHROPIC_API_KEY instead of Anthropic Console key" warning that
      would otherwise appear on every startup.
    * ``ANTHROPIC_MODEL`` / ``ANTHROPIC_SMALL_FAST_MODEL`` — set the
      *initial* active model for Claude Code's session. Selecting a
      builtin model via ``/model`` overrides this at runtime.
    * ``ANTHROPIC_CUSTOM_MODEL_OPTION`` (+ ``_NAME`` / ``_DESCRIPTION``)
      — register the Switchyard-routed model as a permanent entry in
      the ``/model`` picker. Without this, the entry only appears
      while the model is currently selected; once the user toggles to
      a builtin (which causes Claude Code to bypass
      ``ANTHROPIC_BASE_URL`` and route directly to ``api.anthropic.com``),
      the Switchyard entry is dropped from the picker and the user
      can't switch back without restarting. The picker reads these
      env vars on every render, so the entry survives ``/model``
      switches for the lifetime of the Claude Code process.
    * ``ANTHROPIC_CUSTOM_MODEL_OPTION_SUPPORTED_CAPABILITIES`` — optional
      capability override for Claude Code's custom model. Random routing
      uses an empty value because a mixed strong/weak pair should not inherit
      Opus-only thinking/effort request fields from its display name.
    """
    short_label = model.split("/")[-1]
    env = {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_AUTH_TOKEN": "switchyard",
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_SMALL_FAST_MODEL": model,
        "ANTHROPIC_CUSTOM_MODEL_OPTION": model,
        "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1",
        "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME": (
            custom_model_name or f"{short_label} (Switchyard)"
        ),
        "ANTHROPIC_CUSTOM_MODEL_OPTION_DESCRIPTION": (
            custom_model_description or f"Routed via switchyard -> {model}"
        ),
    }
    if custom_model_supported_capabilities is not None:
        env["ANTHROPIC_CUSTOM_MODEL_OPTION_SUPPORTED_CAPABILITIES"] = (
            custom_model_supported_capabilities
        )
    if intake is not None:
        env["ANTHROPIC_CUSTOM_HEADERS"] = _format_anthropic_custom_headers(
            intake.opt_in_headers(),
        )
        env["SWITCHYARD_SESSION_ID"] = intake.session_id
    return env


def _supervise_claude_plain(
    claude_bin: str,
    claude_args: list[str],
    port: int,
    model: str,
    *,
    intake: LaunchIntakeConfig | None = None,
    custom_model_name: str | None = None,
    custom_model_description: str | None = None,
    custom_model_supported_capabilities: str | None = None,
) -> int:
    """Run ``claude`` via plain subprocess (non-TTY / headless fallback).

    ``subprocess.run`` inherits stdin/stdout/stderr so piped use works.
    ``KeyboardInterrupt`` is translated to exit code 130.
    """
    env = os.environ.copy()
    env.update(
        _claude_env(
            port,
            model,
            intake=intake,
            custom_model_name=custom_model_name,
            custom_model_description=custom_model_description,
            custom_model_supported_capabilities=custom_model_supported_capabilities,
        )
    )
    try:
        result = subprocess.run([claude_bin, *claude_args], env=env, check=False)
        return result.returncode
    except KeyboardInterrupt:
        return _EXIT_SIGINT


def _print_ready_banner(port: int, display_model: str) -> None:
    """Write the ready banner to stderr, bypassing the logger silencer above."""
    print_ready_banner(port=port, display_model=display_model)


_TIER_BREAKDOWN_ROWS = TIER_BREAKDOWN_ROWS
_CLASSIFIER_BREAKDOWN_ROWS = CLASSIFIER_BREAKDOWN_ROWS


def _make_footer_fn(
    stats: StatsAccumulator,
    model: str,
    health: ProxyHealthMonitor,
    *,
    tier_breakdown: bool = False,
    classifier_breakdown: bool = False,
    planner_breakdown: bool = False,
) -> Callable[[int], list[tuple[str, int]]]:
    """Return a footer renderer that shows proxy health and live token-usage.
    """
    return LiveStatsFooter(
        stats,
        model,
        health,
        tier_breakdown=tier_breakdown,
        classifier_breakdown=classifier_breakdown,
        planner_breakdown=planner_breakdown,
    ).as_footer_fn()


def _run_claude_with_switchyard(
    switchyard: SwitchyardApp,
    *,
    display_model: str,
    port: int | None,
    claude_args: list[str],
    stats: StatsAccumulator,
    tier_breakdown: bool = False,
    classifier_breakdown: bool = False,
    planner_breakdown: bool = False,
    intake: LaunchIntakeConfig | None = None,
    custom_model_name: str | None = None,
    custom_model_description: str | None = None,
    custom_model_supported_capabilities: str | None = None,
    strategy_summary: str | None = None,
) -> int:
    """Chain-agnostic supervisor: host ``switchyard`` then spawn claude.

    Takes a pre-built :class:`Switchyard` and a display-only model
    name.  The caller decides what's in the chain (single-model
    passthrough, random routing across a preset, latency-service
    pool, …) — this function owns only the uvicorn-in-a-thread +
    ``claude`` supervision + env-var injection boilerplate that is
    identical across those modes.

    ``display_model`` is forwarded to ``ANTHROPIC_MODEL`` /
    ``ANTHROPIC_SMALL_FAST_MODEL`` so Claude Code's ``/model`` picker
    and status line show something sensible. For random-routing chains
    this is a virtual model registered in Switchyard's local model
    registry.

    When stdin is a TTY, ``claude`` runs inside a ``ShellTUI`` that
    draws a live token-usage footer at the bottom of the terminal.
    When stdin is not a TTY (CI, piped input), falls back to a plain
    ``subprocess.run`` so headless use is unaffected.

    Returns the ``claude`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    claude_bin = _find_claude_binary()
    if claude_bin is None:
        logger.error(
            "claude binary not found. Install it with "
            "`curl -fsSL https://claude.ai/install.sh | bash`, "
            "or place it on your PATH."
        )
        return _EXIT_BINARY_NOT_FOUND

    log_path = configure_debug_file_logging(display_model=display_model)
    logger.debug("claude launcher module=%s", __file__)
    resolved_port = port if port is not None else _find_free_port()
    server, thread = _spawn_proxy_thread(switchyard, resolved_port)
    logger.debug(
        "proxy thread started port=%d alive=%s server_started=%s",
        resolved_port,
        thread.is_alive(),
        server.started,
    )

    try:
        if not _wait_ready(resolved_port):
            logger.debug(
                "proxy readiness timed out port=%d thread_alive=%s server_started=%s",
                resolved_port,
                thread.is_alive(),
                server.started,
            )
            print_startup_failure(
                port=resolved_port,
                timeout_s=_READY_TIMEOUT_S,
                log_path=log_path,
            )
            return 1

        suppress_uvicorn_stream_handlers()
        logger.info("proxy ready on port %d", resolved_port)
        if intake is not None:
            print_intake_warning()
        print_ready_banner(
            port=resolved_port,
            display_model=display_model,
            log_path=log_path,
            strategy_summary=strategy_summary,
        )

        health = ProxyHealthMonitor(resolved_port)
        env_overrides = _claude_env(
            resolved_port,
            display_model,
            intake=intake,
            custom_model_name=custom_model_name,
            custom_model_description=custom_model_description,
            custom_model_supported_capabilities=custom_model_supported_capabilities,
        )
        logger.debug(
            "claude env ANTHROPIC_BASE_URL=%s ANTHROPIC_MODEL=%s "
            "ANTHROPIC_CUSTOM_MODEL_OPTION=%s GATEWAY_DISCOVERY=%s "
            "CUSTOM_CAPABILITIES=%r",
            env_overrides.get("ANTHROPIC_BASE_URL"),
            env_overrides.get("ANTHROPIC_MODEL"),
            env_overrides.get("ANTHROPIC_CUSTOM_MODEL_OPTION"),
            env_overrides.get("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"),
            env_overrides.get("ANTHROPIC_CUSTOM_MODEL_OPTION_SUPPORTED_CAPABILITIES"),
        )
        if stdin_is_tty():
            from switchyard.lib.middleware_registry import MiddlewareRegistry
            registry = (
                switchyard if isinstance(switchyard, MiddlewareRegistry) else None
            )
            # If the launcher built a multi-model registry (random-routing
            # tiers, catalog hydration, --routing-profiles entries), surface each
            # model the client picks on its own indented row. Otherwise keep
            # the legacy one-row layout (or the random-routing tier rows).
            # When the caller asks for a tier/classifier breakdown, those
            # win over per-model rows — the tiers ARE the user-meaningful
            # breakdown for random / deterministic routing, even though
            # the registry happens to have multiple model ids (virtual
            # routing model + per-tier passthroughs + discovered catalog).
            multi_model = registry is not None and len(registry.registered_models()) > 1
            tiered_view = tier_breakdown or classifier_breakdown
            footer = LiveStatsFooter(
                stats,
                display_model,
                health,
                tier_breakdown=tier_breakdown,
                classifier_breakdown=classifier_breakdown,
                planner_breakdown=planner_breakdown,
                per_model_rows=1 if (multi_model and not tiered_view) else 0,
                registry=registry,
            )
            tui = ShellTUI(
                command=[claude_bin, *claude_args],
                footer_fn=footer.as_footer_fn(),
                footer_height=footer.height,
                env=env_overrides,
            )
            return tui.run()
        return _supervise_claude_plain(
            claude_bin, claude_args, resolved_port, display_model,
            intake=intake,
            custom_model_name=custom_model_name,
            custom_model_description=custom_model_description,
            custom_model_supported_capabilities=custom_model_supported_capabilities,
        )
    finally:
        server.should_exit = True
        thread.join(timeout=_SHUTDOWN_JOIN_S)


def launch_claude(
    *,
    model: str,
    base_url: str,
    api_key: str,
    port: int | None,
    timeout: float | None,
    claude_args: list[str],
    intake: LaunchIntakeConfig | None = None,
    routing_profiles: str | None = None,
) -> int:
    """Start a passthrough proxy and run ``claude`` against it.

    Single-model UX — ``model`` seeds Claude Code's session, while the
    proxy preserves any model Claude Code sends later so ``/model``
    selections remain effective.

    When ``routing_profiles`` is given, the launcher builds a
    :class:`MiddlewareRegistry` instead of a single chain: ``model`` is
    registered as a tier passthrough, then every entry from the YAML file
    is merged on top via :meth:`MiddlewareRegistry.register`. YAML routes
    win on id conflict. The launcher's stats accumulator is threaded into
    both the launcher's chain and the YAML loader so all traffic records
    into the same accumulator.

    Returns the ``claude`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    _quiet_launch_loggers()
    stats = StatsAccumulator()
    intake_request, intake_response = build_intake_processors(intake)
    switchyard = _build_claude_switchyard(
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        stats=stats,
        extra_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    app: SwitchyardApp = switchyard
    if routing_profiles is not None:
        # Wrap the single chain in a MiddlewareRegistry so YAML routes can
        # merge on top. The launcher's chain registers under `model`; YAML
        # entries land alongside (and override on id conflict).
        from switchyard.lib.middleware_registry import MiddlewareRegistry
        registry = MiddlewareRegistry()
        registry.register(
            model,
            switchyard,
            metadata={
                "description": f"Direct Switchyard route to {model}.",
                "switchyard": {"recipe": "passthrough", "source": "configured"},
            },
        )
        yaml_registry = load_route_bundle_registry(
            routing_profiles,
            stats_accumulator=stats,
        )
        for sub_model, sub_chain, sub_metadata in yaml_registry.items():
            registry.register(sub_model, sub_chain, metadata=sub_metadata)
        app = registry
    return _run_claude_with_switchyard(
        app,
        display_model=model,
        port=port,
        claude_args=claude_args,
        stats=stats,
        intake=intake,
    )




def launch_claude_deterministic_routing(
    *,
    config: DeterministicRoutingConfig,
    port: int | None,
    claude_args: list[str],
    intake: LaunchIntakeConfig | None = None,
    discovery_disabled: bool = False,
) -> int:
    """Start a deterministic-routing proxy and run ``claude`` against it.

    The LLM-classifier chain (classifier → tier selector → per-tier dispatch)
    is wrapped in a :class:`MiddlewareRegistry` whose virtual model is the
    deterministic routing target. Configured strong + weak models register
    as direct passthrough chains so the Claude Code ``/model`` picker can
    override the routing policy. The classifier is not user-selectable.
    """
    from switchyard.cli.command_utils import discover_models
    from switchyard.lib.registry_builders import (
        build_deterministic_routing_registry,
        build_deterministic_routing_switchyard,
        deterministic_routing_virtual_model_id,
    )

    def _discovery_fn(base_url: str, api_key: str) -> list[str]:
        return discover_models(base_url, api_key, disabled=False)

    _quiet_launch_loggers()
    stats = StatsAccumulator()
    intake_request, intake_response = build_intake_processors(intake)
    switchyard = build_deterministic_routing_switchyard(
        config,
        stats,
        pre_routing_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    routing_model = deterministic_routing_virtual_model_id(config)
    discovery_fn = None if discovery_disabled else _discovery_fn
    model_registry = build_deterministic_routing_registry(
        config,
        stats,
        deterministic_routing_switchyard=switchyard,
        routing_model=routing_model,
        discovery_fn=discovery_fn,
        pre_routing_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    return _run_claude_with_switchyard(
        model_registry,
        display_model=routing_model,
        port=port,
        claude_args=claude_args,
        stats=stats,
        tier_breakdown=True,
        classifier_breakdown=True,
        intake=intake,
        custom_model_name="Switchyard deterministic routing",
        custom_model_description=(
            "LLM-classifier routes between "
            f"{config.strong.model} (strong) and {config.weak.model} (weak) "
            f"using {config.classifier.model} (classifier, "
            f"profile={config.profile_name})"
        ),
        custom_model_supported_capabilities="",
        strategy_summary=(
            f"deterministic: classifier={config.classifier.model}, "
            f"strong={config.strong.model}, weak={config.weak.model}, "
            f"profile={config.profile_name}"
        ),
    )


def launch_claude_plan_execute(
    *,
    config: PlanExecuteConfig,
    port: int | None,
    claude_args: list[str],
    intake: LaunchIntakeConfig | None = None,
    discovery_disabled: bool = False,
) -> int:
    """Start a plan-execute proxy and run ``claude`` against it.

    The plan-execute chain (planner request-processor → executor backend)
    is wrapped in a :class:`MiddlewareRegistry` whose virtual model is
    the plan-execute target. The executor model registers as a direct
    passthrough so the Claude Code ``/model`` picker can override the
    routing policy. The planner is *not* user-selectable — it's the
    routing logic, not a destination.
    """
    from switchyard.cli.command_utils import discover_models
    from switchyard.lib.registry_builders import (
        build_plan_execute_registry,
        build_plan_execute_switchyard,
        plan_execute_virtual_model_id,
    )

    def _discovery_fn(base_url: str, api_key: str) -> list[str]:
        return discover_models(base_url, api_key, disabled=False)

    _quiet_launch_loggers()
    stats = StatsAccumulator()
    intake_request, intake_response = build_intake_processors(intake)
    switchyard = build_plan_execute_switchyard(
        config,
        stats,
        pre_routing_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    routing_model = plan_execute_virtual_model_id(config)
    discovery_fn = None if discovery_disabled else _discovery_fn
    model_registry = build_plan_execute_registry(
        config,
        stats,
        plan_execute_switchyard=switchyard,
        routing_model=routing_model,
        discovery_fn=discovery_fn,
        pre_routing_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    return _run_claude_with_switchyard(
        model_registry,
        display_model=routing_model,
        port=port,
        claude_args=claude_args,
        stats=stats,
        tier_breakdown=False,
        classifier_breakdown=False,
        planner_breakdown=True,
        intake=intake,
        custom_model_name="Switchyard plan-execute",
        custom_model_description=(
            f"Strong planner ({config.planner.model}) drafts a plan "
            f"every {config.cadence_n} turn(s); cheap executor "
            f"({config.executor.model}) continues from the plan."
        ),
        custom_model_supported_capabilities="",
        strategy_summary=(
            f"plan-execute: planner={config.planner.model}, "
            f"executor={config.executor.model}, "
            f"cadence={config.cadence_n}"
        ),
    )
