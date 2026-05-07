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

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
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
) -> None:
    """Write proxy/stats details to stderr before the child takes over."""
    base = f"http://127.0.0.1:{port}"
    lines = [
        "",
        f"  switchyard ready → {display_model}",
        f"    proxy:  {base}",
        f"    stats:  curl -s {base}/v1/routing/stats | python3 -m json.tool",
    ]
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
