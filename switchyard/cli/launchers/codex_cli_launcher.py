# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""One-command ``codex`` + V2 proxy supervisor.

Sibling of :mod:`switchyard.core.launchers.claude_code_launcher`, but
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

Deliberately a near-duplicate of ``claude_code_launcher.py`` (file
lookup, free-port scan, uvicorn-in-a-thread, supervised subprocess)
rather than sharing helpers — keeping the working ``launch claude``
code path stable is the explicit requirement.

When ``codex`` exits (or Ctrl-C), the proxy thread is torn down cleanly.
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
from typing import TYPE_CHECKING, Any

from switchyard.cli.launchers.launch_intake_config import (
    build_intake_processors,
    print_intake_warning,
)
from switchyard.lib.backends.openai_llm_backend import OpenAILLMBackend
from switchyard.lib.chat_request.base import ChatRequest
from switchyard.lib.factories.random_routing import RandomRoutingConfig
from switchyard.lib.llm_client import OpenAILLMClient
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import RequestProcessor
from switchyard.lib.switchyard import SwitchyardV2
from switchyard.lib.translators.default_response_translator import (
    DefaultResponseTranslator,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from switchyard.cli.launchers.launch_intake_config import (
        LaunchIntakeConfig,
    )
    from switchyard.lib.roles import ResponseProcessor

logger = logging.getLogger(__name__)

_READY_TIMEOUT_S = 10.0
_SHUTDOWN_JOIN_S = 3.0
_EXIT_BINARY_NOT_FOUND = 127
_EXIT_SIGINT = 130

# Identifier we register the transient provider under via ``-c`` overrides.
# Arbitrary — codex only cares that ``model_provider`` matches a key in
# ``model_providers``.  Kept short so the ``codex`` argv stays readable.
_PROVIDER_ID = "switchyard"


class _ModelRewriteRequestProcessor(RequestProcessor):
    """Force-rewrite ``request.body['model']`` to a fixed value.

    Same shape as the namesake in ``claude_code_launcher.py`` — duplicated
    on purpose so this module is independent of any private symbol there.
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


def _wait_ready(server: Any, timeout_s: float | None = None) -> bool:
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
    *,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> SwitchyardV2:
    """OpenAI translation chain — model-rewrite → OpenAI backend → translator.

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
            *extra_request_processors,
            _ModelRewriteRequestProcessor(model),
        ],
        backend=OpenAILLMBackend(client),
        response_processors=list(extra_response_processors),
        translator=DefaultResponseTranslator(),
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
    thread = threading.Thread(target=server.run, name="launch-codex-proxy", daemon=True)
    thread.start()
    return server, thread


def _format_codex_http_headers(headers: dict[str, str]) -> str:
    """Encode header dict as a TOML inline table for codex's ``-c`` flag.

    Codex parses each ``-c key=value`` pair as TOML, so the value side has
    to be a literal inline-table string with double-quoted keys/values.
    """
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
    overrides = _provider_overrides(port, intake=intake)

    env = os.environ.copy()
    env["OPENAI_API_KEY"] = "switchyard"
    if intake is not None:
        env["SWITCHYARD_SESSION_ID"] = intake.session_id

    try:
        result = subprocess.run(
            [codex_bin, *overrides, "-m", model, *codex_args],
            env=env, check=False,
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

    # Silence INFO chatter from every logger that shares our stderr with
    # codex's TUI.  Same reasoning as ``launch_claude``: each of these
    # would otherwise interleave with the interactive UI and corrupt the
    # rendering — endpoint registration, per-request HTTP access logs,
    # SDK retry chatter, etc.  WARNING / ERROR still surface.
    for noisy in ("switchyard", "httpx", "uvicorn", "uvicorn.access",
                  "uvicorn.error", "openai", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Keep this module's logger at INFO so the launch-ready status line
    # still renders before codex takes over the terminal.
    logger.setLevel(logging.INFO)

    resolved_port = port if port is not None else _find_free_port()
    server, thread = _spawn_proxy_thread(switchyard, resolved_port)

    try:
        if not _wait_ready(server):
            logger.error(
                "switchyard: proxy failed to become ready within %.1fs",
                _READY_TIMEOUT_S,
            )
            return 1

        if intake is not None:
            print_intake_warning()

        # One concise status line before handing off to codex.
        logger.info(
            "switchyard → %s (proxy :%d)", display_model, resolved_port,
        )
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

    When ``intake`` is provided, the in-process proxy gets the intake-sink
    processors attached and the spawned ``codex`` is given the per-request
    opt-in headers via ``model_providers.switchyard.http_headers``.

    Returns the ``codex`` process's exit code (or ``127`` if the
    binary wasn't found, ``130`` on Ctrl-C).
    """
    intake_request, intake_response = build_intake_processors(intake)
    switchyard = _build_switchyard(
        model, api_key, base_url, timeout,
        extra_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    return _run_codex_with_switchyard(
        switchyard,
        display_model=model,
        port=port,
        codex_args=codex_args,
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

    from switchyard.lib.recipes import SwitchyardV2Recipes

    intake_request, intake_response = build_intake_processors(intake)
    switchyard = SwitchyardV2Recipes.random_routing_recipe(
        config,
        extra_request_processors=intake_request,
        extra_response_processors=intake_response,
    )
    return _run_codex_with_switchyard(
        switchyard,
        display_model=config.strong.model,
        port=port,
        codex_args=codex_args,
        intake=intake,
    )
