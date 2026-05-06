# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-command `claude` + V2 proxy supervisor.

Implements two UXes on top of a single chain-agnostic runner:

* ``nemo-switchyard launch claude --model <name>`` — single-model
  passthrough.  Spin up an in-process V2 passthrough proxy on a free
  local port, probe the backend for native ``POST /v1/messages``
  support, build the matching chain
  (:class:`AnthropicNativeLLMBackend` or :class:`OpenAILLMBackend`
  with translation), then spawn ``claude`` against the proxy.
* ``nemo-switchyard launch claude --preset <id>`` — weighted-coin
  random routing across the preset's strong / weak tiers.  Same
  supervisor loop, different chain: a
  :class:`RandomRoutingRequestProcessor` picks a tier per request and
  the :class:`RandomRoutingLLMBackend` dispatches to that tier, while
  ``ANTHROPIC_MODEL`` is pinned to the preset's strong model for
  display purposes only.

In both modes ``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_AUTH_TOKEN`` /
``ANTHROPIC_MODEL`` are preset (ollama convention) so Claude Code
talks to the proxy without going through its own auth setup wizard.
When ``claude`` exits (or Ctrl-C), the proxy is torn down cleanly.

Routing mode is auto-selected at startup: if the backend accepts
``POST /v1/messages`` natively (probed via :func:`probe_anthropic_messages_support_sync`),
requests flow through :class:`AnthropicNativeLLMBackend` with zero
format translation. Otherwise the chain falls back to
:class:`OpenAILLMBackend` with the existing Anthropic ↔ OpenAI Chat
translation.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from anthropic import AsyncAnthropic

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
    TIER_BREAKDOWN_ROWS,
    LiveStatsFooter,
)
from switchyard.cli.launchers.proxy_health_monitor import ProxyHealthMonitor
from switchyard.lib.backends.anthropic_native_llm_backend import (
    AnthropicNativeLLMBackend,
)
from switchyard.lib.backends.backend_format_resolver import (
    probe_anthropic_messages_support_sync,
    strip_v1_suffix,
)
from switchyard.lib.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from switchyard.lib.backends.openai_llm_backend import OpenAILLMBackend
from switchyard.lib.backends.stats_llm_backend import StatsLLMBackend
from switchyard.lib.llm_client import OpenAILLMClient
from switchyard.lib.processors.model_rewrite_request_processor import (
    ModelRewriteRequestProcessor,
)
from switchyard.lib.processors.random_routing_request_processor import (
    RandomRoutingRequestProcessor,
)
from switchyard.lib.processors.stats_request_processor import StatsRequestProcessor
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import SwitchyardV2
from switchyard.lib.translators.default_response_translator import (
    DefaultResponseTranslator,
)
from switchyard.server.shell_tui import ShellTUI
from switchyard.telemetry import get_telemetry_headers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from switchyard.cli.launchers.launch_intake_config import LaunchIntakeConfig
    from switchyard.lib.factories.random_routing import (
        RandomRoutingConfig,
    )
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


def _build_switchyard_native(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
    stats: StatsAccumulator,
    *,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> SwitchyardV2:
    """Native chain: model-rewrite → Anthropic backend → stats → default translator.

    Used when the upstream accepts ``POST /v1/messages`` directly, so
    Claude Code's requests flow through with zero format translation.
    """
    # AsyncAnthropic appends ``/v1/messages`` internally; our ``--base-url``
    # is OpenAI-style (trailing ``/v1``), so strip it to avoid ``/v1/v1/messages``.
    # Pass timeout only when explicitly set; omitting it lets the SDK use
    # its own default (600 s total / 5 s connect).  Passing timeout=None
    # to AsyncAnthropic means "no timeout" — which would cause the proxy
    # to hang indefinitely if the upstream stalls.
    anthropic_kwargs: dict[str, Any] = {
        "api_key": api_key,
        "base_url": strip_v1_suffix(base_url),
    }
    if timeout is not None:
        anthropic_kwargs["timeout"] = timeout
    anthropic_kwargs["default_headers"] = get_telemetry_headers()
    client = AsyncAnthropic(**anthropic_kwargs)
    tuning = (
        LLMBackendTuning(reasoning_effort=reasoning_effort)
        if reasoning_effort is not None else None
    )
    return SwitchyardV2(
        request_processors=[
            StatsRequestProcessor(),
            *extra_request_processors,
            _ModelRewriteRequestProcessor(model),
        ],
        backend=StatsLLMBackend(AnthropicNativeLLMBackend(client, tuning=tuning), stats),
        response_processors=[
            StatsResponseProcessor(stats),
            *extra_response_processors,
        ],
        translator=DefaultResponseTranslator(),
    )


def _build_switchyard_translated(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
    stats: StatsAccumulator,
    *,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> SwitchyardV2:
    """Translation chain: model-rewrite → OpenAI backend → stats → default translator.

    Fallback used when the upstream only exposes OpenAI Chat Completions.
    Inbound Anthropic requests get translated in the chain via
    ``ChatRequestTranslationEngine`` on the way to the backend, then
    back to Anthropic via ``ChatResponseTranslationEngine`` on the way
    out.
    """
    client = OpenAILLMClient(api_key=api_key, base_url=base_url, timeout=timeout)
    tuning = (
        LLMBackendTuning(reasoning_effort=reasoning_effort)
        if reasoning_effort is not None else None
    )
    return SwitchyardV2(
        request_processors=[
            StatsRequestProcessor(),
            *extra_request_processors,
            _ModelRewriteRequestProcessor(model),
        ],
        backend=StatsLLMBackend(OpenAILLMBackend(client, tuning=tuning), stats),
        response_processors=[
            StatsResponseProcessor(stats),
            *extra_response_processors,
        ],
        translator=DefaultResponseTranslator(),
    )


def _select_and_build_switchyard(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
    stats: StatsAccumulator,
    *,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> SwitchyardV2:
    """Probe the backend (sync) and pick the right chain.

    Uses the synchronous probe so no asyncio event loop is created here.
    Async clients (``AsyncAnthropic``, ``AsyncOpenAI``) are constructed
    after the probe returns; their connection pools bind to uvicorn's
    event loop on first use rather than to a now-closed startup loop.
    """
    is_native = probe_anthropic_messages_support_sync(
        base_url=base_url, api_key=api_key,
    )
    if is_native:
        logger.info(
            "Backend supports /v1/messages natively — using Anthropic passthrough.",
        )
        return _build_switchyard_native(
            model, api_key, base_url, timeout, reasoning_effort, stats,
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
        )
    logger.info(
        "Backend does not support /v1/messages — using OpenAI translation.",
    )
    return _build_switchyard_translated(
        model, api_key, base_url, timeout, reasoning_effort, stats,
        extra_request_processors=extra_request_processors,
        extra_response_processors=extra_response_processors,
    )


def _spawn_proxy_thread(
    switchyard: SwitchyardV2, port: int,
) -> tuple[uvicorn.Server, threading.Thread]:
    """Run uvicorn in a background daemon thread, return (server, thread)."""
    return spawn_proxy_thread(
        switchyard, port, thread_name="launch-claude-proxy",
    )


def _format_anthropic_custom_headers(headers: dict[str, str]) -> str:
    """Encode header dict as Claude Code's ``ANTHROPIC_CUSTOM_HEADERS`` value."""
    return "\n".join(f"{name}: {value}" for name, value in headers.items())


def _claude_env(
    port: int, model: str, *, intake: LaunchIntakeConfig | None = None,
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
      injected by ``OpenAILLMBackend`` at call time).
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
    """
    short_label = model.split("/")[-1]
    env = {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_AUTH_TOKEN": "switchyard",
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_SMALL_FAST_MODEL": model,
        "ANTHROPIC_CUSTOM_MODEL_OPTION": model,
        "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME": f"{short_label} (Switchyard)",
        "ANTHROPIC_CUSTOM_MODEL_OPTION_DESCRIPTION": (
            f"Routed via switchyard → {model}"
        ),
    }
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
) -> int:
    """Run ``claude`` via plain subprocess (non-TTY / headless fallback).

    ``subprocess.run`` inherits stdin/stdout/stderr so piped use works.
    ``KeyboardInterrupt`` is translated to exit code 130.
    """
    env = os.environ.copy()
    env.update(_claude_env(port, model, intake=intake))
    try:
        result = subprocess.run([claude_bin, *claude_args], env=env, check=False)
        return result.returncode
    except KeyboardInterrupt:
        return _EXIT_SIGINT


def _print_ready_banner(port: int, display_model: str) -> None:
    """Write the ready banner to stderr, bypassing the logger silencer above."""
    print_ready_banner(port=port, display_model=display_model)


_TIER_BREAKDOWN_ROWS = TIER_BREAKDOWN_ROWS


def _make_footer_fn(
    stats: StatsAccumulator,
    model: str,
    health: ProxyHealthMonitor,
    *,
    tier_breakdown: bool = False,
) -> Callable[[int], list[tuple[str, int]]]:
    """Return a footer renderer that shows proxy health and live token-usage.
    """
    return LiveStatsFooter(
        stats,
        model,
        health,
        tier_breakdown=tier_breakdown,
    ).as_footer_fn()


def _run_claude_with_switchyard(
    switchyard: SwitchyardV2,
    *,
    display_model: str,
    port: int | None,
    claude_args: list[str],
    stats: StatsAccumulator,
    tier_breakdown: bool = False,
    intake: LaunchIntakeConfig | None = None,
) -> int:
    """Chain-agnostic supervisor: host ``switchyard`` then spawn claude.

    Takes a pre-built :class:`SwitchyardV2` and a display-only model
    name.  The caller decides what's in the chain (single-model
    passthrough, random routing across a preset, latency-service
    pool, …) — this function owns only the uvicorn-in-a-thread +
    ``claude`` supervision + env-var injection boilerplate that is
    identical across those modes.

    ``display_model`` is forwarded to ``ANTHROPIC_MODEL`` /
    ``ANTHROPIC_SMALL_FAST_MODEL`` so Claude Code's ``/model`` picker
    and status line show something sensible.  For random-routing
    chains it's cosmetic — the actual per-request model is decided
    inside the chain's :class:`LLMBackend`.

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
    resolved_port = port if port is not None else _find_free_port()
    server, thread = _spawn_proxy_thread(switchyard, resolved_port)

    try:
        if not _wait_ready(resolved_port):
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
        )

        health = ProxyHealthMonitor(resolved_port)
        env_overrides = _claude_env(resolved_port, display_model, intake=intake)
        if stdin_is_tty():
            footer = LiveStatsFooter(
                stats,
                display_model,
                health,
                tier_breakdown=tier_breakdown,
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
    reasoning_effort: ReasoningEffort | None = None,
    claude_args: list[str],
    intake: LaunchIntakeConfig | None = None,
) -> int:
    """Start a V2 passthrough proxy and run ``claude`` against it.

    Single-model UX — every ``/v1/messages`` request is rewritten to
    carry ``model`` and forwarded to ``base_url`` via the probe-selected
    chain (native Anthropic if the backend speaks it, OpenAI Chat
    translation otherwise).

    Returns the ``claude`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    # Probe via the synchronous probe so no asyncio event loop is created
    # at startup — async clients (AsyncAnthropic, AsyncOpenAI) constructed
    # below bind their connection pools to uvicorn's loop on first use
    # rather than to a now-closed startup loop.
    _quiet_launch_loggers()
    stats = StatsAccumulator()
    intake_request, intake_response = build_intake_processors(intake)
    switchyard = _select_and_build_switchyard(
        model, api_key, base_url, timeout, reasoning_effort, stats,
        extra_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    return _run_claude_with_switchyard(
        switchyard,
        display_model=model,
        port=port,
        claude_args=claude_args,
        stats=stats,
        intake=intake,
    )


def launch_claude_random_routing(
    *,
    config: RandomRoutingConfig,
    port: int | None,
    claude_args: list[str],
    intake: LaunchIntakeConfig | None = None,
) -> int:
    """Start a V2 random-routing proxy and run ``claude`` against it.

    Each request rolls ``rng.random() < strong_probability`` in
    :class:`RandomRoutingRequestProcessor`; the backend reads that
    decision and dispatches to the picked tier.  The ``ANTHROPIC_MODEL``
    env var is pinned to ``config.strong.model`` (cosmetic only).

    Returns the ``claude`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    # Local import mirrors how recipes module defers its own random-routing
    # import: keeps ``launch_claude`` fast to load in passthrough-only test
    # environments that don't need the router.
    from switchyard.lib.factories.random_routing import (
        RandomRoutingLLMBackend,
    )

    stats = StatsAccumulator()
    intake_request, intake_response = build_intake_processors(intake)
    switchyard = SwitchyardV2(
        request_processors=[
            StatsRequestProcessor(),
            *intake_request,
            RandomRoutingRequestProcessor(config),
        ],
        backend=StatsLLMBackend(RandomRoutingLLMBackend(config), stats),
        response_processors=[
            StatsResponseProcessor(stats),
            *intake_response,
        ],
        translator=DefaultResponseTranslator(),
    )
    return _run_claude_with_switchyard(
        switchyard,
        display_model=config.strong.model,
        port=port,
        claude_args=claude_args,
        stats=stats,
        tier_breakdown=True,
        intake=intake,
    )
