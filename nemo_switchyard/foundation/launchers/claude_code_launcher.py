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
  supervisor loop, different chain: the
  :class:`RandomRoutingLLMBackend` picks a tier per request so every
  Claude Code call is a fresh coin toss, while ``ANTHROPIC_MODEL`` is
  pinned to the preset's strong model for display purposes only (the
  router rewrites ``body["model"]`` regardless).

In both modes ``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_AUTH_TOKEN`` /
``ANTHROPIC_MODEL`` are preset (ollama convention) so Claude Code
talks to the proxy without going through its own auth setup wizard.
When ``claude`` exits (or Ctrl-C), the proxy is torn down cleanly.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import uvicorn
from anthropic import AsyncAnthropic

from nemo_switchyard.core.llm_client import OpenAILLMClient
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.foundation.infra.backends.anthropic_messages_probe import (
    probe_anthropic_messages_support,
    strip_v1_suffix,
)
from nemo_switchyard.foundation.infra.backends.anthropic_native_llm_backend import (
    AnthropicNativeLLMBackend,
)
from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.infra.backends.openai_llm_backend import OpenAILLMBackend
from nemo_switchyard.foundation.infra.roles import RequestProcessor
from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2
from nemo_switchyard.foundation.infra.translators.default_response_translator import (
    DefaultResponseTranslator,
)
from nemo_switchyard.foundation.server.switchyard_v2_app import build_switchyard_v2_app

if TYPE_CHECKING:
    from nemo_switchyard.foundation.usage_cases.random_routing import (
        RandomRoutingConfig,
    )

logger = logging.getLogger(__name__)

_READY_TIMEOUT_S = 10.0
_SHUTDOWN_JOIN_S = 3.0
_EXIT_BINARY_NOT_FOUND = 127
_EXIT_SIGINT = 130


def _quiet_launch_loggers() -> None:
    """Keep dependency chatter out of Claude Code's terminal UI."""

    # Silence INFO chatter from every logger that shares our stderr with
    # Claude Code's TUI. Without this, each of the following interleaves
    # with the interactive UI and corrupts the rendering:
    #   * nemo_switchyard.* — endpoint registration, client init, router picks
    #   * httpx/httpcore — one INFO line per upstream HTTP call
    #   * uvicorn / uvicorn.access — HTTP access log per request
    #   * openai / anthropic — SDK retry / rate-limit chatter
    # WARNING / ERROR still surface so real problems aren't hidden.
    for noisy in (
        "nemo_switchyard",
        "httpx",
        "httpcore",
        "uvicorn",
        "uvicorn.access",
        "uvicorn.error",
        "openai",
        "anthropic",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Keep *this* module's logger at INFO so launch-ready status still renders.
    logger.setLevel(logging.INFO)


class _ModelRewriteRequestProcessor(RequestProcessor):
    """Force-rewrite ``request.body['model']`` to a fixed value.

    Works for any ``ChatRequest`` subclass — Anthropic / OpenAI Chat /
    Responses all expose a top-level ``model`` key in their body dict.
    Kept private here because there's only one consumer today; promote
    to ``foundation/infra/`` if a second one shows up.
    """

    def __init__(self, model: str) -> None:
        self._model = model

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        # ChatRequest subclasses (Anthropic/OpenAI Chat/Responses) all expose
        # a top-level ``body["model"]`` key via their provider TypedDict.
        # The abstract base doesn't declare ``body``, so mypy can't see it.
        request.body["model"] = self._model  # type: ignore[attr-defined]
        return request


def _find_free_port() -> int:
    """Bind to ``127.0.0.1:0``, let the OS pick, return the chosen port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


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


def _wait_ready(server: uvicorn.Server, timeout_s: float | None = None) -> bool:
    """Poll ``server.started`` until true or timeout elapses."""
    deadline = time.monotonic() + (
        timeout_s if timeout_s is not None else _READY_TIMEOUT_S
    )
    while time.monotonic() < deadline:
        if server.started:
            return True
        time.sleep(0.05)
    return False


def _build_switchyard_native(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
) -> SwitchyardV2:
    """Native chain: model-rewrite → Anthropic backend → default translator.

    Used when the upstream accepts ``POST /v1/messages`` directly, so
    Claude Code's requests flow through with zero format translation.
    """
    # AsyncAnthropic appends ``/v1/messages`` internally; our ``--base-url``
    # is OpenAI-style (trailing ``/v1``), so strip it to avoid ``/v1/v1/messages``.
    client = AsyncAnthropic(
        api_key=api_key, base_url=strip_v1_suffix(base_url), timeout=timeout,
    )
    tuning = (
        LLMBackendTuning(reasoning_effort=reasoning_effort)
        if reasoning_effort is not None else None
    )
    return SwitchyardV2(
        request_processors=[_ModelRewriteRequestProcessor(model)],
        backend=AnthropicNativeLLMBackend(client, tuning=tuning),
        translator=DefaultResponseTranslator(),
    )


def _build_switchyard_translated(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
) -> SwitchyardV2:
    """Translation chain: model-rewrite → OpenAI backend → default translator.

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
        request_processors=[_ModelRewriteRequestProcessor(model)],
        backend=OpenAILLMBackend(client, tuning=tuning),
        translator=DefaultResponseTranslator(),
    )


async def _select_and_build_switchyard(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
) -> SwitchyardV2:
    """Probe the backend and pick the right chain.

    Probes ``{base_url}/v1/messages`` with :func:`probe_anthropic_messages_support`
    once at startup. If the upstream accepts Anthropic-shaped requests,
    return a native-passthrough chain; otherwise return the translation
    chain (identical to the pre-probe behavior).
    """
    is_native = await probe_anthropic_messages_support(
        base_url=base_url, api_key=api_key,
    )
    if is_native:
        logger.info(
            "Backend supports /v1/messages natively — using Anthropic passthrough.",
        )
        return _build_switchyard_native(
            model, api_key, base_url, timeout, reasoning_effort,
        )
    logger.info(
        "Backend does not support /v1/messages — using OpenAI translation.",
    )
    return _build_switchyard_translated(
        model, api_key, base_url, timeout, reasoning_effort,
    )


def _spawn_proxy_thread(
    switchyard: SwitchyardV2, port: int,
) -> tuple[uvicorn.Server, threading.Thread]:
    """Run uvicorn in a background daemon thread, return (server, thread)."""
    app = build_switchyard_v2_app(switchyard)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="launch-claude-proxy", daemon=True)
    thread.start()
    return server, thread


def _supervise_claude(
    claude_bin: str,
    claude_args: list[str],
    port: int,
    model: str,
) -> int:
    """Run ``claude`` with proxy env injected; return its exit code.

    ``subprocess.run`` inherits stdin/stdout/stderr so the interactive
    shell works. ``KeyboardInterrupt`` during the child is translated
    to 130 so callers can surface a meaningful exit code.

    Env injection matches the ollama convention for routing Claude Code
    to a custom endpoint, plus ``ANTHROPIC_MODEL`` from V1's
    ``run_claude_trace.sh`` for display-layer correctness:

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
    * ``ANTHROPIC_MODEL`` / ``ANTHROPIC_SMALL_FAST_MODEL`` — pin Claude
      Code's display-layer model selection to the same ``--model`` we
      route to, so the ``/model`` picker shows the right name rather
      than the built-in Anthropic defaults. Without this, Claude shows
      e.g. ``Opus 4.7`` in the picker while requests silently get
      rewritten by ``_ModelRewriteRequestProcessor`` on the way out.
      Setting both ensures background tasks (Claude's "small fast
      model" for summarization, etc.) route through the same backend.
    """
    env = os.environ.copy()
    env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{port}"
    env["ANTHROPIC_AUTH_TOKEN"] = "switchyard"
    env["ANTHROPIC_API_KEY"] = ""
    env["ANTHROPIC_MODEL"] = model
    env["ANTHROPIC_SMALL_FAST_MODEL"] = model

    try:
        result = subprocess.run([claude_bin, *claude_args], env=env, check=False)
        return result.returncode
    except KeyboardInterrupt:
        return _EXIT_SIGINT


def _print_ready_banner(port: int, display_model: str) -> None:
    """Write the ready banner to stderr, bypassing the logger silencer above."""
    base = f"http://127.0.0.1:{port}"
    lines = [
        "",
        f"  switchyard ready → {display_model}",
        f"    proxy:  {base}",
        f"    stats:  curl -s {base}/v1/routing/stats | python3 -m json.tool",
        "",
    ]
    sys.stderr.write("\n".join(lines) + "\n")
    sys.stderr.flush()


def _run_claude_with_switchyard(
    switchyard: SwitchyardV2,
    *,
    display_model: str,
    port: int | None,
    claude_args: list[str],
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
    """
    claude_bin = _find_claude_binary()
    if claude_bin is None:
        logger.error(
            "claude binary not found. Install it with "
            "`curl -fsSL https://claude.ai/install.sh | bash`, "
            "or place it on your PATH."
        )
        return _EXIT_BINARY_NOT_FOUND

    _quiet_launch_loggers()

    resolved_port = port if port is not None else _find_free_port()
    server, thread = _spawn_proxy_thread(switchyard, resolved_port)

    try:
        if not _wait_ready(server):
            logger.error(
                "switchyard: proxy failed to become ready within %.1fs",
                _READY_TIMEOUT_S,
            )
            return 1

        _print_ready_banner(resolved_port, display_model)
        return _supervise_claude(
            claude_bin, claude_args, resolved_port, display_model,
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
) -> int:
    """Start a V2 passthrough proxy and run ``claude`` against it.

    Single-model UX — every ``/v1/messages`` request is rewritten to
    carry ``model`` and forwarded to ``base_url`` via the probe-selected
    chain (native Anthropic if the backend speaks it, OpenAI Chat
    translation otherwise).

    Returns the ``claude`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    # Probe first, then build the right chain. ``asyncio.run`` is fine
    # here — we're on the main thread with no existing event loop, and
    # uvicorn's own loop runs in a separate thread inside the runner.
    _quiet_launch_loggers()
    switchyard = asyncio.run(
        _select_and_build_switchyard(
            model, api_key, base_url, timeout, reasoning_effort,
        ),
    )
    return _run_claude_with_switchyard(
        switchyard,
        display_model=model,
        port=port,
        claude_args=claude_args,
    )


def launch_claude_random_routing(
    *,
    config: RandomRoutingConfig,
    port: int | None,
    claude_args: list[str],
) -> int:
    """Start a V2 random-routing proxy and run ``claude`` against it.

    Each request rolls ``rng.random() < strong_probability`` inside
    the :class:`RandomRoutingLLMBackend`; the picked tier's model
    and wire format are used for that request only.  The
    ``ANTHROPIC_MODEL`` env var is pinned to ``config.strong.model``
    (cosmetic only — the router rewrites the body model per request).

    Returns the ``claude`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    # Local import mirrors how recipes module defers its own
    # random-routing import: keeps ``launch_claude`` fast to load in
    # passthrough-only test environments that don't need the router.
    from nemo_switchyard.foundation.infra.recipes import SwitchyardV2Recipes

    switchyard = SwitchyardV2Recipes.random_routing_recipe(config)
    return _run_claude_with_switchyard(
        switchyard,
        display_model=config.strong.model,
        port=port,
        claude_args=claude_args,
    )
