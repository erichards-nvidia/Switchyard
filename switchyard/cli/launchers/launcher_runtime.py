# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared proxy/runtime helpers for one-command launchers."""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn

from switchyard.cli.config.user_config import get_user_config_dir
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.switchyard import Switchyard
from switchyard.server.switchyard_app import build_switchyard_app

_debug_file_handler: logging.FileHandler | None = None
log = logging.getLogger(__name__)


#: System CA bundle paths to try (Debian/Ubuntu, RHEL/CentOS/Fedora).
_SYSTEM_CA_BUNDLE_CANDIDATES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/cert.pem",
)


def ensure_system_ssl_trust() -> None:
    """Point Python's TLS at the system CA bundle when one is available.

    The classifier path uses the OpenAI Python SDK → httpx, which defaults
    to certifi's CA bundle. On Linux dev environments behind a corporate
    outbound SSL intercept (NVIDIA dev boxes are one), certifi doesn't
    include the intercept CA — every classifier call fails with
    ``Connection error`` at TLS handshake. Curl and the Rust backend
    (``rustls-tls-native-roots`` feature) use the OS keystore at
    ``/etc/ssl/certs/ca-certificates.crt`` which *does* include the
    intercept CA. Setting ``SSL_CERT_FILE`` tells Python's httpx /
    OpenAI SDK to do the same.

    No-op when ``SSL_CERT_FILE`` is already set (user override wins) or
    when no known system bundle path exists (macOS without an explicit
    bundle; we don't touch the Mac keychain path).
    """
    if os.environ.get("SSL_CERT_FILE"):
        return
    for candidate in _SYSTEM_CA_BUNDLE_CANDIDATES:
        if os.path.exists(candidate):
            os.environ["SSL_CERT_FILE"] = candidate
            return


def find_free_port() -> int:
    """Bind to ``127.0.0.1:0``, let the OS pick, return the chosen port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


def wait_for_proxy_ready(port: int, *, timeout_s: float) -> bool:
    """Probe ``GET /health`` until HTTP 200 or timeout."""
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5):
                return True
        except Exception:
            time.sleep(0.05)
    return False


def spawn_proxy_thread(
    switchyard: Switchyard | MiddlewareRegistry,
    port: int,
    *,
    thread_name: str,
) -> tuple[uvicorn.Server, threading.Thread]:
    """Run uvicorn in a background daemon thread."""
    app = build_switchyard_app(switchyard)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)

    def _run_server() -> None:
        try:
            server.run()
        except Exception:
            log.debug("uvicorn server thread crashed on port %d", port, exc_info=True)
            raise

    thread = threading.Thread(target=_run_server, name=thread_name, daemon=True)
    thread.start()
    log.debug(
        "spawned proxy thread name=%s port=%d alive=%s",
        thread.name,
        port,
        thread.is_alive(),
    )
    return server, thread


def configure_debug_file_logging(*, display_model: str) -> Path:
    """Move launcher diagnostics to a per-run debug log and return its path."""
    global _debug_file_handler

    log_dir = get_user_config_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"switchyard-{os.getpid()}.log"

    if _debug_file_handler is not None:
        _debug_file_handler.close()

    # Truncate any prior file under this pid (only matters if a stale launch
    # left one behind), then open the FileHandler in append + delay mode.
    # Background: uvicorn's startup runs `logging.config.dictConfig(...)`,
    # which internally calls `logging.shutdown()` on every registered handler.
    # `FileHandler.close()` then sets `stream=None` AND sets `_closed=True`.
    # If we'd opened in mode="w", `FileHandler.emit()` refuses to reopen the
    # stream (to avoid silently truncating the file a second time), and every
    # subsequent log line vanishes — the handler is still attached but
    # streamless. Append + delay sidesteps this: the handler is allowed to
    # reopen its stream on demand, and the file content is preserved.
    log_path.write_text("", encoding="utf-8")
    file_handler = logging.FileHandler(
        log_path, mode="a", encoding="utf-8", delay=True,
    )
    _debug_file_handler = file_handler
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    ))

    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.WARNING)

    for name in (
        "switchyard",
        "httpx",
        "httpcore",
        "openai",
        "anthropic",
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
    ):
        logger = logging.getLogger(name)
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        logger.addHandler(file_handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

    logging.getLogger("switchyard").info(
        "=== switchyard debug log: model=%s pid=%d ===",
        display_model,
        os.getpid(),
    )
    return log_path


def silence_launch_loggers(*, local_logger: logging.Logger) -> None:
    """Keep dependency chatter out of a child process terminal UI."""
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
    local_logger.setLevel(logging.INFO)


def suppress_uvicorn_stream_handlers() -> None:
    """Remove uvicorn stdout/stderr handlers after startup."""
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        for handler in logger.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                continue
            logger.removeHandler(handler)
            handler.close()
        if _debug_file_handler is not None and _debug_file_handler not in logger.handlers:
            logger.addHandler(_debug_file_handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False


def stdin_is_tty() -> bool:
    """Return whether stdin is a usable TTY."""
    try:
        return os.isatty(sys.stdin.fileno())
    except Exception:
        return False


def print_ready_banner(
    *,
    port: int,
    display_model: str,
    log_path: Path | None = None,
    strategy_summary: str | None = None,
) -> None:
    """Write proxy/stats details to stderr before the child takes over.

    ``strategy_summary`` (e.g. ``"plan-execute: planner=Opus, executor=Nemotron,
    cadence=2"``) renders as an extra line under the ready row when the
    launcher selected a non-passthrough routing strategy. Omit for the
    single-model passthrough path.
    """
    base = f"http://127.0.0.1:{port}"
    lines = [
        "",
        f"  switchyard ready → {display_model}",
    ]
    if strategy_summary:
        lines.append(f"    strategy: {strategy_summary}")
    lines.extend([
        f"    proxy:  {base}",
        f"    stats:  curl -s {base}/v1/routing/stats | python3 -m json.tool",
    ])
    if log_path is not None:
        lines.append(f"    debug:  {log_path}")
    lines.append("")
    sys.stderr.write("\n".join(lines) + "\n")
    sys.stderr.flush()


def print_startup_failure(*, port: int, timeout_s: float, log_path: Path) -> None:
    """Write proxy startup failure details to stderr."""
    sys.stderr.write(
        f"switchyard: proxy failed to become ready within {timeout_s:.1f}s — "
        f"GET http://127.0.0.1:{port}/health never returned 200\n"
        f"Check {log_path} for details.\n"
    )
    sys.stderr.flush()
