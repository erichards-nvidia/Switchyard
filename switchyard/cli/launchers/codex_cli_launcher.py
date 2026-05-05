# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-command ``codex`` + V2 proxy supervisor.

Sibling of :mod:`switchyard.cli.launchers.claude_code_launcher`, but
spawns the OpenAI Codex CLI instead of Claude Code:

* ``nemo-switchyard launch codex --model <name>`` — single-model
  passthrough.  Spin up an in-process V2 passthrough proxy on a free
  local port, wire up an OpenAI Chat backend with a model-rewrite
  request processor, then spawn ``codex`` against the proxy.

Codex is OpenAI-Responses-API-only (the inbound request hits
``POST /v1/responses`` on the proxy), and its built-in ``openai``
provider does **not** honor ``OPENAI_BASE_URL``.  Pointing it at a
custom endpoint requires defining a ``[model_providers.<id>]`` block in
``~/.codex/config.toml`` *or* injecting one transiently via repeated
``-c`` flags.  We use the second path so the user's existing
``config.toml`` is untouched and the proxy is fully self-contained.

Shared launcher helpers handle the proxy process, debug logging, and live
Switchyard stats footer so Codex and Claude Code expose the same operator
surface.

When ``codex`` exits (or Ctrl-C), the proxy thread is torn down cleanly.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Sequence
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
from switchyard.cli.launchers.live_stats_footer import LiveStatsFooter
from switchyard.cli.launchers.proxy_health_monitor import ProxyHealthMonitor
from switchyard.lib.backends.openai_llm_backend import OpenAILLMBackend
from switchyard.lib.backends.stats_llm_backend import StatsLLMBackend
from switchyard.lib.factories.random_routing import (
    RandomRoutingConfig,
    RandomRoutingLLMBackend,
)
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

if TYPE_CHECKING:
    from switchyard.cli.launchers.launch_intake_config import LaunchIntakeConfig
    from switchyard.lib.roles import RequestProcessor, ResponseProcessor

logger = logging.getLogger(__name__)

_READY_TIMEOUT_S = 10.0
_SHUTDOWN_JOIN_S = 3.0
_EXIT_BINARY_NOT_FOUND = 127
_EXIT_SIGINT = 130

# Identifier we register the transient provider under via ``-c`` overrides.
# Arbitrary — codex only cares that ``model_provider`` matches a key in
# ``model_providers``.  Kept short so the ``codex`` argv stays readable.
_PROVIDER_ID = "switchyard"


_ModelRewriteRequestProcessor = ModelRewriteRequestProcessor
_find_free_port = find_free_port


def _find_codex_binary() -> str | None:
    """Locate the ``codex`` executable.

    Checks ``$PATH`` first, then falls back to the two paths Codex's
    installers commonly write to: ``~/.npm-global/bin/codex`` (the
    ``npm install -g @openai/codex`` default on machines that pin npm's
    global prefix) and ``~/.local/bin/codex`` (alternative layouts).
    """
    path_hit = shutil.which("codex")
    if path_hit:
        return path_hit
    for candidate in (
        Path.home() / ".npm-global" / "bin" / "codex",
        Path.home() / ".local" / "bin" / "codex",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _wait_ready(port: int, timeout_s: float = _READY_TIMEOUT_S) -> bool:
    """Probe ``GET /health`` until HTTP 200 or timeout."""
    return wait_for_proxy_ready(port, timeout_s=timeout_s)


def _build_switchyard(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    stats: StatsAccumulator,
    *,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> SwitchyardV2:
    """OpenAI translation chain with live stats.

    Codex always speaks ``POST /v1/responses``; ``OpenAILLMBackend``
    translates that to Chat Completions on the way to the upstream via
    :class:`ChatRequestTranslationEngine`, and
    :class:`DefaultResponseTranslator` dispatches on the original
    request type so Responses-API inbound stays Responses-API outbound.
    No backend probe is needed — unlike ``launch_claude``, codex doesn't
    have a "native passthrough" path to fall through to.
    """
    client = OpenAILLMClient(api_key=api_key, base_url=base_url, timeout=timeout)
    return SwitchyardV2(
        request_processors=[
            StatsRequestProcessor(),
            *extra_request_processors,
            _ModelRewriteRequestProcessor(model),
        ],
        backend=StatsLLMBackend(OpenAILLMBackend(client), stats),
        response_processors=[
            StatsResponseProcessor(stats),
            *extra_response_processors,
        ],
        translator=DefaultResponseTranslator(),
    )


def _spawn_proxy_thread(
    switchyard: SwitchyardV2, port: int,
) -> tuple[uvicorn.Server, threading.Thread]:
    """Run uvicorn in a background daemon thread, return (server, thread)."""
    return spawn_proxy_thread(
        switchyard, port, thread_name="launch-codex-proxy",
    )


def _format_codex_http_headers(headers: dict[str, str]) -> str:
    """Encode header dict as a TOML inline table for codex's ``-c`` flag."""
    parts = ", ".join(f'"{name}"="{value}"' for name, value in headers.items())
    return "{" + parts + "}"


def _provider_overrides(
    port: int, *, intake: LaunchIntakeConfig | None = None,
) -> list[str]:
    """Build the ``-c key=value`` argv pairs that point codex at the proxy.

    Codex's ``-c`` flag takes a dotted ``key=value`` pair and parses the
    value as TOML, so string values must be wrapped in literal double
    quotes inside the argv string.

    Six overrides:

    * ``model_provider="switchyard"`` — switch the active provider.
    * ``model_providers.switchyard.name="switchyard"`` — display name.
    * ``model_providers.switchyard.base_url="http://127.0.0.1:<port>/v1"``
      — point at the local proxy.
    * ``model_providers.switchyard.wire_api="responses"`` — codex's
      Responses-API wire format, which our
      :class:`SwitchyardV2ResponsesEndpoint` accepts at ``/v1/responses``.
    * ``model_providers.switchyard.env_key="OPENAI_API_KEY"`` — name of
      the env var codex reads the bearer token from.
    * ``model_providers.switchyard.requires_openai_auth=false`` — opt
      out of the OAuth/login flow that the built-in ``openai`` provider
      uses; we want the env-key path, full stop.
    """
    base_url = f"http://127.0.0.1:{port}/v1"
    overrides = [
        "-c", f'model_provider="{_PROVIDER_ID}"',
        "-c", f'model_providers.{_PROVIDER_ID}.name="{_PROVIDER_ID}"',
        "-c", f'model_providers.{_PROVIDER_ID}.base_url="{base_url}"',
        "-c", f'model_providers.{_PROVIDER_ID}.wire_api="responses"',
        "-c", f'model_providers.{_PROVIDER_ID}.env_key="OPENAI_API_KEY"',
        "-c", f"model_providers.{_PROVIDER_ID}.requires_openai_auth=false",
    ]
    if intake is not None:
        headers_toml = _format_codex_http_headers(intake.opt_in_headers())
        overrides.extend([
            "-c", f"model_providers.{_PROVIDER_ID}.http_headers={headers_toml}",
        ])
    return overrides


def _codex_env(*, intake: LaunchIntakeConfig | None = None) -> dict[str, str]:
    """Environment that makes Codex accept the transient Switchyard provider."""
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = "switchyard"
    if intake is not None:
        env["SWITCHYARD_SESSION_ID"] = intake.session_id
    return env


def _codex_command(
    codex_bin: str,
    codex_args: list[str],
    port: int,
    model: str,
    *,
    intake: LaunchIntakeConfig | None = None,
) -> list[str]:
    """Build the exact Codex argv for the transient Switchyard provider."""
    return [
        codex_bin,
        *_provider_overrides(port, intake=intake),
        "-m",
        model,
        *codex_args,
    ]


def _supervise_codex(
    codex_bin: str,
    codex_args: list[str],
    port: int,
    model: str,
    *,
    intake: LaunchIntakeConfig | None = None,
) -> int:
    """Run ``codex`` with proxy provider injected; return its exit code.

    ``subprocess.run`` inherits stdin/stdout/stderr so the interactive
    TUI works.  ``KeyboardInterrupt`` during the child is translated to
    130 so callers can surface a meaningful exit code.

    Argv layout:

    * Six ``-c`` overrides from :func:`_provider_overrides` register
      the transient ``switchyard`` provider and switch to it (no edits
      to ``~/.codex/config.toml``).
    * ``-m <model>`` pins the model on the codex side so its session
      header / status line shows the right name.  The proxy's
      :class:`_ModelRewriteRequestProcessor` rewrites it again as a
      safety net in case codex sends a different model in the body
      (e.g. for background summarization).
    * Caller-supplied ``codex_args`` (anything after the ``--``
      sentinel) are forwarded last so they can override our flags.

    Env tweak: ``OPENAI_API_KEY="switchyard"`` — opaque placeholder
    that satisfies codex's "no env_key set, refusing to start"
    precondition.  The proxy ignores the inbound ``Authorization``
    header; the real upstream credential is injected by
    :class:`OpenAILLMBackend` at call time.
    """
    try:
        result = subprocess.run(
            _codex_command(codex_bin, codex_args, port, model, intake=intake),
            env=_codex_env(intake=intake),
            check=False,
        )
        return result.returncode
    except KeyboardInterrupt:
        return _EXIT_SIGINT


def _run_codex_with_switchyard(
    switchyard: SwitchyardV2,
    *,
    display_model: str,
    port: int | None,
    codex_args: list[str],
    stats: StatsAccumulator,
    tier_breakdown: bool = False,
    intake: LaunchIntakeConfig | None = None,
) -> int:
    """Chain-agnostic supervisor: host ``switchyard`` then spawn codex."""
    codex_bin = _find_codex_binary()
    if codex_bin is None:
        logger.error(
            "codex binary not found. Install it with "
            "`npm install -g @openai/codex`, or place it on your PATH.",
        )
        return _EXIT_BINARY_NOT_FOUND

    silence_launch_loggers(local_logger=logger)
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

        if stdin_is_tty():
            footer = LiveStatsFooter(
                stats,
                display_model,
                ProxyHealthMonitor(resolved_port),
                tier_breakdown=tier_breakdown,
            )
            return ShellTUI(
                command=_codex_command(
                    codex_bin,
                    codex_args,
                    resolved_port,
                    display_model,
                    intake=intake,
                ),
                footer_fn=footer.as_footer_fn(),
                footer_height=footer.height,
                env=_codex_env(intake=intake),
            ).run()

        return _supervise_codex(
            codex_bin, codex_args, resolved_port, display_model,
            intake=intake,
        )
    finally:
        server.should_exit = True
        thread.join(timeout=_SHUTDOWN_JOIN_S)


def launch_codex(
    *,
    model: str,
    base_url: str,
    api_key: str,
    port: int | None,
    timeout: float | None,
    codex_args: list[str],
    intake: LaunchIntakeConfig | None = None,
) -> int:
    """Start a V2 passthrough proxy and run ``codex`` against it.

    Single-model UX — every ``/v1/responses`` request has its model
    rewritten to ``model`` and forwarded to ``base_url`` via the
    OpenAI translation chain.

    Returns the ``codex`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    stats = StatsAccumulator()
    intake_request, intake_response = build_intake_processors(intake)
    switchyard = _build_switchyard(
        model,
        api_key,
        base_url,
        timeout,
        stats,
        extra_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    return _run_codex_with_switchyard(
        switchyard,
        display_model=model,
        port=port,
        codex_args=codex_args,
        stats=stats,
        intake=intake,
    )


def launch_codex_random_routing(
    *,
    config: RandomRoutingConfig,
    port: int | None,
    codex_args: list[str],
    intake: LaunchIntakeConfig | None = None,
) -> int:
    """Start a V2 random-routing proxy and run ``codex`` against it."""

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
    return _run_codex_with_switchyard(
        switchyard,
        display_model=config.strong.model,
        port=port,
        codex_args=codex_args,
        stats=stats,
        tier_breakdown=True,
        intake=intake,
    )
