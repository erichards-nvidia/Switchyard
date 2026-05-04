# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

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
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from anthropic import AsyncAnthropic

from switchyard.cli.config.user_config import get_user_config_dir
from switchyard.cli.launchers.launch_intake_config import (
    build_intake_processors,
    print_intake_warning,
)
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
from switchyard.lib.chat_request.base import ChatRequest
from switchyard.lib.live_stats_collector import LiveStatsCollector
from switchyard.lib.llm_client import OpenAILLMClient
from switchyard.lib.processors.stats_response_processor_live_collector import (
    StatsResponseProcessor,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import RequestProcessor
from switchyard.lib.switchyard import SwitchyardV2
from switchyard.lib.translators.default_response_translator import (
    DefaultResponseTranslator,
)
from switchyard.telemetry import get_telemetry_headers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from switchyard.cli.launchers.launch_intake_config import (
        LaunchIntakeConfig,
    )
    from switchyard.lib.factories.random_routing import (
        RandomRoutingConfig,
    )
    from switchyard.lib.roles import ResponseProcessor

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
    #   * switchyard.* — endpoint registration, client init, router picks
    #   * httpx/httpcore — one INFO line per upstream HTTP call
    #   * uvicorn / uvicorn.access — HTTP access log per request
    #   * openai / anthropic — SDK retry / rate-limit chatter
    # WARNING / ERROR still surface so real problems aren't hidden.
    for noisy in (
        "switchyard",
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


def _wait_ready(port: int, timeout_s: float = _READY_TIMEOUT_S) -> bool:
    """Probe ``GET /health`` until HTTP 200 or timeout.

    More reliable than polling ``server.started``: a successful HTTP
    response confirms the socket is bound, the event loop is running,
    *and* the FastAPI lifespan completed — the minimal bar for the
    server to handle real requests.
    """
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5):
                return True
        except Exception:
            time.sleep(0.05)
    return False


class ProxyHealthMonitor:
    """Periodic liveness probe for the in-process proxy.

    Designed to be called from the footer-render thread: ``poll()``
    runs a quick ``GET /health`` check when the check interval has
    elapsed, caches the result, and returns immediately otherwise —
    no blocking on non-check frames.

    Not thread-safe; intended for single-thread (footer loop) use only.
    """

    _CHECK_INTERVAL_S = 2.0

    def __init__(self, port: int) -> None:
        self._url = f"http://127.0.0.1:{port}/health"
        self._healthy: bool | None = None  # None = not yet checked
        self._last_check: float = 0.0

    def poll(self) -> None:
        """Run a health check if the check interval has elapsed."""
        now = time.monotonic()
        if now - self._last_check < self._CHECK_INTERVAL_S:
            return
        self._last_check = now
        try:
            with urllib.request.urlopen(self._url, timeout=0.5):
                self._healthy = True
        except Exception:
            self._healthy = False

    @property
    def indicator(self) -> tuple[str, int]:
        """Return ``(styled_str, visible_width)`` for the footer.

        ``●`` in bright-green (healthy), yellow (not yet checked),
        or bright-red (unhealthy).
        """
        if self._healthy is None:
            return "\x1b[33m●\x1b[0m", 1
        return ("\x1b[92m●\x1b[0m", 1) if self._healthy else ("\x1b[91m●\x1b[0m", 1)


def _build_switchyard_native(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
    collector: LiveStatsCollector,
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
    anthropic_kwargs: dict[str, Any] = {"api_key": api_key, "base_url": strip_v1_suffix(base_url)}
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
            *extra_request_processors,
            _ModelRewriteRequestProcessor(model),
        ],
        backend=AnthropicNativeLLMBackend(client, tuning=tuning),
        response_processors=[
            StatsResponseProcessor(collector),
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
    collector: LiveStatsCollector,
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
            *extra_request_processors,
            _ModelRewriteRequestProcessor(model),
        ],
        backend=OpenAILLMBackend(client, tuning=tuning),
        response_processors=[
            StatsResponseProcessor(collector),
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
    collector: LiveStatsCollector,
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
            model, api_key, base_url, timeout, reasoning_effort, collector,
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
        )
    logger.info(
        "Backend does not support /v1/messages — using OpenAI translation.",
    )
    return _build_switchyard_translated(
        model, api_key, base_url, timeout, reasoning_effort, collector,
        extra_request_processors=extra_request_processors,
        extra_response_processors=extra_response_processors,
    )


def _spawn_proxy_thread(
    switchyard: SwitchyardV2, port: int,
) -> tuple[Any, threading.Thread]:
    """Run uvicorn in a background daemon thread, return (server, thread)."""
    import uvicorn

    from switchyard.server.switchyard_v2_app import build_switchyard_v2_app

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


def _format_anthropic_custom_headers(headers: dict[str, str]) -> str:
    """Encode header dict as Claude Code's ``ANTHROPIC_CUSTOM_HEADERS`` value.

    Claude Code parses this env var as one ``Name: Value`` pair per line.
    Newline-separated so the entire payload survives a single env-var slot.
    """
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
    env: dict[str, str] = {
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


_TIER_BREAKDOWN_ROWS = 3
"""Footer height when ``tier_breakdown=True``: 1 aggregate row + up to 2 tier rows.

Random routing today has exactly two tiers (strong / weak); the limit is set
here rather than dynamically so ``ShellTUI``'s scroll region stays stable
across the session even before any traffic has rolled.
"""


def _make_footer_fn(
    collector: LiveStatsCollector,
    model: str,
    health: ProxyHealthMonitor,
    *,
    tier_breakdown: bool = False,
) -> Callable[[int], list[tuple[str, int]]]:
    """Return a footer renderer that shows proxy health and live token-usage.

    Two layouts:

    * ``tier_breakdown=False`` (passthrough — single backend): one row::

        ● switchyard · <model-short> · N req · P in  C out  [K cached]

    * ``tier_breakdown=True`` (random routing — strong/weak split): three
      rows, aggregate on top and per-tier breakdown stacked below::

        ● switchyard · N req · P in  C out  [K cached]
          strong  <model-short>  N req · P in  C out
          weak    <model-short>  N req · P in  C out

      Per-tier rows render in stable ``strong → weak → other`` order so
      the footer doesn't flicker between paints.  Rows are padded to
      :data:`_TIER_BREAKDOWN_ROWS` so ``ShellTUI``'s reserved scroll
      region stays consistent before any traffic has hit a tier.

    The leading ``●`` is green (healthy), yellow (not yet checked), or
    red (unhealthy).  Visible width is tracked manually so ANSI escape
    codes don't skew the padding in ``ShellTUI._draw_footer``.
    """
    model_short = model.split("/")[-1]

    def _render(cols: int) -> list[tuple[str, int]]:
        health.poll()
        s = collector.snapshot()

        h_str, h_w = health.indicator

        # Aggregate row.  Drop the model name from the prefix when
        # tier_breakdown=True — the per-tier rows below carry per-model
        # detail, and a single name on the aggregate row would lie about
        # which tier served any given request.
        if tier_breakdown:
            prefix_plain = f" switchyard · {s.request_count:,} req"
        else:
            prefix_plain = f" switchyard · {model_short} · {s.request_count:,} req"
        prefix_styled = f"\x1b[2m{prefix_plain}\x1b[0m"

        # prompt_tokens already sums base input + cache reads + cache writes
        # (see ModelStats docstring), so display it directly.
        in_plain = f" · {s.prompt_tokens:,} in"
        in_styled = f" · \x1b[96m{s.prompt_tokens:,}\x1b[0m in"

        out_plain = f"  {s.completion_tokens:,} out"
        out_styled = f"  \x1b[92m{s.completion_tokens:,}\x1b[0m out"

        if s.cache_read_tokens:
            cache_plain = f"  {s.cache_read_tokens:,} cached"
            cache_styled = f"  \x1b[33m{s.cache_read_tokens:,}\x1b[0m cached"
        else:
            cache_plain = cache_styled = ""

        line = " " + h_str + prefix_styled + in_styled + out_styled + cache_styled
        visible = (
            1 + h_w + len(prefix_plain) + len(in_plain) + len(out_plain) + len(cache_plain)
        )
        rows: list[tuple[str, int]] = [(line, visible)]

        if tier_breakdown:
            for name, b in collector.tier_breakdown():
                tier_label = (b.tier or "other").ljust(6)
                m_short = name.split("/")[-1]
                row_plain = (
                    f"   {tier_label}  {m_short}  "
                    f"{b.calls:,} req · {b.prompt_tokens:,} in  "
                    f"{b.completion_tokens:,} out"
                )
                row_styled = (
                    f"\x1b[2m   {tier_label}\x1b[0m  "
                    f"\x1b[1m{m_short}\x1b[0m  "
                    f"\x1b[2m{b.calls:,} req · \x1b[0m"
                    f"\x1b[96m{b.prompt_tokens:,}\x1b[0m in  "
                    f"\x1b[92m{b.completion_tokens:,}\x1b[0m out"
                )
                rows.append((row_styled, len(row_plain)))
                if len(rows) >= _TIER_BREAKDOWN_ROWS:
                    break
            # Pad to the reserved height so ShellTUI doesn't blank-out
            # rows that haven't been written yet (would flash).
            while len(rows) < _TIER_BREAKDOWN_ROWS:
                rows.append(("", 0))

        return rows

    return _render


def _run_claude_with_switchyard(
    switchyard: SwitchyardV2,
    *,
    display_model: str,
    port: int | None,
    claude_args: list[str],
    collector: LiveStatsCollector,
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

    # Redirect logging to a file so nothing corrupts the ShellTUI terminal.
    #
    # Why NOT root logger:
    #   uvicorn calls logging.config.dictConfig() during startup (in its own
    #   thread).  That call re-adds StreamHandlers to "uvicorn" / "uvicorn.access"
    #   pointing at stderr/stdout — AFTER we stripped root.  We can suppress
    #   those post-startup (see below), but we can't predict what other libs do
    #   to root.
    #
    # Why per-logger with propagate=False:
    #   We attach the file handler directly to "switchyard", "httpx", etc.
    #   with propagate=False.  dictConfig never touches these loggers so the
    #   file handler survives.  The root logger is left with no handlers and
    #   level=WARNING — any unrecognised lib that propagates to root is silently
    #   dropped.
    log_dir = get_user_config_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"switchyard-{os.getpid()}.log"
    _fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    _fh.setLevel(logging.DEBUG)
    _fh.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    ))

    # Strip root's StreamHandler (added by basicConfig in main()).
    _root = logging.getLogger()
    for _h in _root.handlers[:]:
        _root.removeHandler(_h)
        _h.close()
    _root.setLevel(logging.WARNING)

    # Attach file handler to the loggers we care about.
    for _name in ("switchyard", "httpx", "openai", "anthropic"):
        _lg = logging.getLogger(_name)
        _lg.addHandler(_fh)
        _lg.setLevel(logging.DEBUG)
        _lg.propagate = False  # don't also emit to root

    # Write an opener so we can confirm the file is live.
    logging.getLogger("switchyard").info(
        "=== switchyard debug log: model=%s pid=%d ===", display_model, os.getpid(),
    )

    resolved_port = port if port is not None else _find_free_port()
    server, thread = _spawn_proxy_thread(switchyard, resolved_port)

    try:
        if not _wait_ready(resolved_port):
            sys.stderr.write(
                f"switchyard: proxy failed to become ready within {_READY_TIMEOUT_S:.1f}s — "
                f"GET http://127.0.0.1:{resolved_port}/health never returned 200\n"
                f"Check {log_path} for details.\n"
            )
            sys.stderr.flush()
            return 1

        # Suppress uvicorn's StreamHandlers now that startup is complete.
        # uvicorn.Config.configure_logging() calls dictConfig() inside the
        # background thread, which re-adds StreamHandlers pointing at
        # stderr/stdout to "uvicorn", "uvicorn.error", and "uvicorn.access".
        # We must remove them here (after startup so we don't race) to
        # prevent uvicorn's periodic access-log lines from corrupting the
        # ShellTUI scroll region.
        for _uname in ("uvicorn", "uvicorn.error", "uvicorn.access"):
            _ulg = logging.getLogger(_uname)
            for _uh in _ulg.handlers[:]:
                _ulg.removeHandler(_uh)
                _uh.close()
            _ulg.setLevel(logging.CRITICAL)
            _ulg.propagate = False

        logger.info("proxy ready on port %d", resolved_port)

        if intake is not None:
            print_intake_warning()

        sys.stderr.write(
            f"switchyard → {display_model} (proxy :{resolved_port})"
            f"  [debug log: {log_path}]\n"
        )
        sys.stderr.flush()

        health = ProxyHealthMonitor(resolved_port)
        env_overrides = _claude_env(resolved_port, display_model, intake=intake)
        try:
            _stdin_is_tty = os.isatty(sys.stdin.fileno())
        except Exception:
            _stdin_is_tty = False
        if _stdin_is_tty:
            from switchyard.server.shell_tui import ShellTUI

            tui = ShellTUI(
                command=[claude_bin, *claude_args],
                footer_fn=_make_footer_fn(
                    collector, display_model, health,
                    tier_breakdown=tier_breakdown,
                ),
                footer_height=_TIER_BREAKDOWN_ROWS if tier_breakdown else 1,
                env=env_overrides,
            )
            return tui.run()
        else:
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

    When ``intake`` is provided, the in-process proxy gets the intake-sink
    processors attached and the spawned ``claude`` is given the per-request
    opt-in headers so every turn ships to NMP intake.

    Returns the ``claude`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    # Probe via the synchronous probe so no asyncio event loop is created
    # at startup — async clients (AsyncAnthropic, AsyncOpenAI) constructed
    # below bind their connection pools to uvicorn's loop on first use
    # rather than to a now-closed startup loop.
    _quiet_launch_loggers()
    collector = LiveStatsCollector()
    intake_request, intake_response = build_intake_processors(intake)
    switchyard = _select_and_build_switchyard(
        model, api_key, base_url, timeout, reasoning_effort, collector,
        extra_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    return _run_claude_with_switchyard(
        switchyard,
        display_model=model,
        port=port,
        claude_args=claude_args,
        collector=collector,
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

    Each request rolls ``rng.random() < strong_probability`` inside
    the :class:`RandomRoutingLLMBackend`; the picked tier's model
    and wire format are used for that request only.  The
    ``ANTHROPIC_MODEL`` env var is pinned to ``config.strong.model``
    (cosmetic only — the router rewrites the body model per request).

    Returns the ``claude`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    # Local import mirrors how recipes module defers its own random-routing
    # import: keeps ``launch_claude`` fast to load in passthrough-only test
    # environments that don't need the router.
    from switchyard.lib.factories.random_routing import (
        RandomRoutingLLMBackend,
    )

    collector = LiveStatsCollector()
    intake_request, intake_response = build_intake_processors(intake)
    from switchyard.lib.roles import LLMBackend

    switchyard = SwitchyardV2(
        request_processors=intake_request,
        backend=cast(LLMBackend, RandomRoutingLLMBackend(config)),
        response_processors=[
            StatsResponseProcessor(collector),
            *intake_response,
        ],
        translator=DefaultResponseTranslator(),
    )
    return _run_claude_with_switchyard(
        switchyard,
        display_model=config.strong.model,
        port=port,
        claude_args=claude_args,
        collector=collector,
        tier_breakdown=True,
        intake=intake,
    )
