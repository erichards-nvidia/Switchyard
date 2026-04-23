"""Shared fixtures for V2 passthrough e2e tests.

Hosts the ``v2_passthrough_server`` fixture — a single subprocess-launched
``nemo-switchyard-v2 passthrough`` server, reused across every file in
this package so the server starts once per pytest session rather than
once per file.  Three sibling test files (Chat Completions, Responses,
Anthropic Messages) share the same running server.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Generator

import pytest

from tests.offline_production_tests.conftest import (
    REPO_ROOT,
    find_free_port,
    get_nvidia_config,
    stop_server_subprocess,
    wait_for_server,
)

logger = logging.getLogger("offline_tests.v2.fixtures")

V2_SERVER_STARTUP_TIMEOUT = 60.0


def _start_v2_passthrough_server(
    port: int,
    api_key: str,
    base_url: str,
) -> subprocess.Popen:
    """Launch ``nemo-switchyard-v2 passthrough`` as a subprocess.

    Invoked via ``python -m nemo_switchyard.foundation.server.run_server_v2``
    (not ``.venv/bin/nemo-switchyard-v2``) so the tests are independent of
    whether the editable-install script shim has been regenerated.

    Uses ``--inbound both`` so the one server exposes all three V2
    inbound formats (``/v1/chat/completions``, ``/v1/responses``,
    ``/v1/messages``) simultaneously.  The Chat Completions, Responses,
    and Anthropic sibling test files can then share this single server.
    """
    cmd = [
        sys.executable,
        "-m",
        "nemo_switchyard.foundation.server.run_server_v2",
        "passthrough",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--inbound", "both",
        "--api-key", api_key,
        "--base-url", base_url,
    ]

    env = os.environ.copy()
    env.setdefault("OPENAI_API_KEY", api_key)

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        env=env,
    )


@pytest.fixture(scope="session")
def nvidia_config() -> dict:
    """NVIDIA inference-api configuration shared across V2 e2e tests."""
    config = get_nvidia_config()
    if not config["api_key"]:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY or add "
            "secrets/secrets.json with a 'nvidia' section."
        )
    return config


@pytest.fixture(scope="session")
def v2_passthrough_server(nvidia_config: dict) -> Generator[dict, None, None]:
    """Start a real ``SwitchyardV2`` passthrough server on a free port.

    Session-scoped: all V2 e2e files (Chat Completions, Responses,
    Anthropic Messages) share this one running server, saving ~2s of
    server startup per file and keeping subprocess count low.

    Yields a dict with::

        {"process": Popen, "port": int, "base_url": str, "model": str}
    """
    port = find_free_port()

    logger.info("")
    logger.info(f"[V2Passthrough] {'=' * 60}")
    logger.info("[V2Passthrough] Starting SwitchyardV2 passthrough server")
    logger.info(f"[V2Passthrough] Port:    {port}")
    logger.info(f"[V2Passthrough] Backend: {nvidia_config['base_url']}")
    logger.info(f"[V2Passthrough] Model:   {nvidia_config['model']}")
    logger.info(f"[V2Passthrough] {'=' * 60}")

    proc = _start_v2_passthrough_server(
        port=port,
        api_key=nvidia_config["api_key"],
        base_url=nvidia_config["base_url"],
    )

    server_ready = wait_for_server(
        port,
        timeout=V2_SERVER_STARTUP_TIMEOUT,
        server_name="V2Passthrough",
    )
    if not server_ready:
        stop_server_subprocess(proc)
        stdout = proc.stdout.read().decode() if proc.stdout else ""
        stderr = proc.stderr.read().decode() if proc.stderr else ""
        pytest.fail(
            f"V2 passthrough server failed to start within "
            f"{V2_SERVER_STARTUP_TIMEOUT}s.\n"
            f"stdout: {stdout[:2000]}\n"
            f"stderr: {stderr[:2000]}"
        )

    base_url = f"http://127.0.0.1:{port}"
    logger.info(f"[V2Passthrough] Server ready at {base_url}")

    yield {
        "process": proc,
        "port": port,
        "base_url": base_url,
        "model": nvidia_config["model"],
    }

    logger.info("[V2Passthrough] Shutting down server...")
    stop_server_subprocess(proc)
    logger.info("[V2Passthrough] Server stopped")
