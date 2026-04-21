"""One-command `claude` + V2 passthrough proxy supervisor.

Implements the ``nemo-switchyard-v2 launch claude --model <name>`` UX:
spin up an in-process V2 passthrough proxy on a free local port, wait
for it to be ready, then spawn ``claude`` as a foreground child with
``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_AUTH_TOKEN`` / ``ANTHROPIC_MODEL``
preset (ollama convention) so Claude Code talks to the proxy without
going through its own auth setup wizard. When ``claude`` exits (or
Ctrl-C), the proxy is torn down cleanly.

Every ``/v1/messages`` request from Claude Code is force-rewritten to
carry ``--model`` regardless of what Claude Code sent, so the user's
chosen model on the backend (e.g. NVIDIA Inference Hub) is always what
runs — mirroring the ``ollama launch claude --model X`` mental model.
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import uvicorn

from nemo_switchyard.core.llm_client import OpenAILLMClient
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.foundation.infra.app import build_switchyard_v2_app
from nemo_switchyard.foundation.infra.default_response_translator import (
    DefaultResponseTranslator,
)
from nemo_switchyard.foundation.infra.openai_llm_backend import OpenAILLMBackend
from nemo_switchyard.foundation.infra.roles import RequestProcessor
from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2

logger = logging.getLogger(__name__)

_READY_TIMEOUT_S = 10.0
_SHUTDOWN_JOIN_S = 3.0
_EXIT_BINARY_NOT_FOUND = 127
_EXIT_SIGINT = 130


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


def _build_switchyard(
    model: str,
    api_key: str,
    base_url: str,
    timeout: float | None,
) -> SwitchyardV2:
    """Assemble a V2 chain: model-rewrite → OpenAI backend → default translator."""
    client = OpenAILLMClient(api_key=api_key, base_url=base_url, timeout=timeout)
    return SwitchyardV2(
        request_processors=[_ModelRewriteRequestProcessor(model)],
        backend=OpenAILLMBackend(client),
        translator=DefaultResponseTranslator(),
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


def launch_claude(
    *,
    model: str,
    base_url: str,
    api_key: str,
    port: int | None,
    timeout: float | None,
    claude_args: list[str],
) -> int:
    """Start a V2 passthrough proxy and run ``claude`` against it.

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

    # Silence INFO chatter from every logger that shares our stderr with
    # Claude Code's TUI. Without this, each of the following interleaves
    # with the interactive UI and corrupts the rendering:
    #   * nemo_switchyard.* — endpoint registration, client init
    #   * httpx — one INFO line per upstream HTTP call (spams constantly
    #     as the user types in the shell)
    #   * uvicorn / uvicorn.access — HTTP access log per request
    #   * openai — SDK retry / rate-limit chatter
    # WARNING / ERROR still surface so real problems aren't hidden.
    for noisy in ("nemo_switchyard", "httpx", "uvicorn", "uvicorn.access",
                  "uvicorn.error", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Keep *this* module's logger at INFO so the launch-ready status line
    # still renders. Only fires once before claude takes over the terminal.
    logger.setLevel(logging.INFO)

    resolved_port = port if port is not None else _find_free_port()
    switchyard = _build_switchyard(model, api_key, base_url, timeout)
    server, thread = _spawn_proxy_thread(switchyard, resolved_port)

    try:
        if not _wait_ready(server):
            logger.error(
                "switchyard: proxy failed to become ready within %.1fs",
                _READY_TIMEOUT_S,
            )
            return 1

        # One concise status line before handing off to claude.
        logger.info("switchyard → %s (proxy :%d)", model, resolved_port)
        return _supervise_claude(claude_bin, claude_args, resolved_port, model)
    finally:
        server.should_exit = True
        thread.join(timeout=_SHUTDOWN_JOIN_S)
