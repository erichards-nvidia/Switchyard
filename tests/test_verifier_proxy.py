# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import importlib.util
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[1]
PROXY_MODULE = REPO / "benchmark" / "closed_book_proxy" / "proxy" / "verifier_proxy.py"


def _load_proxy_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("switchyard_verifier_proxy", PROXY_MODULE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"external-ok\n")
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, *_args: object) -> None:
        return


async def _proxy_request(proxy_port: int, request: str) -> str:
    reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
    writer.write(request.encode())
    await writer.drain()
    chunks: list[bytes] = []
    while chunk := await reader.read(4096):
        chunks.append(chunk)
    writer.close()
    await writer.wait_closed()
    return b"".join(chunks).decode(errors="replace")


async def test_verifier_proxy_requires_auth_and_forwards_http(monkeypatch) -> None:
    module = _load_proxy_module()
    token = "test-token"
    monkeypatch.setenv("VERIFIER_PROXY_TOKEN", token)

    target_port = _free_port()
    target = ThreadingHTTPServer(("127.0.0.1", target_port), _Handler)
    target_thread = threading.Thread(target=target.serve_forever, daemon=True)
    target_thread.start()

    proxy = await asyncio.start_server(module._handle_client, "127.0.0.1", 0)
    proxy_port = int(proxy.sockets[0].getsockname()[1])

    try:
        denied = await _proxy_request(
            proxy_port,
            (
                f"GET http://127.0.0.1:{target_port}/health HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{target_port}\r\n"
                "\r\n"
            ),
        )
        assert "407 Proxy Authentication Required" in denied

        credential = base64.b64encode(f"verifier:{token}".encode()).decode()
        allowed = await _proxy_request(
            proxy_port,
            (
                f"GET http://127.0.0.1:{target_port}/health HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{target_port}\r\n"
                f"Proxy-Authorization: Basic {credential}\r\n"
                "\r\n"
            ),
        )
        assert "200 OK" in allowed
        assert "external-ok" in allowed
    finally:
        proxy.close()
        await proxy.wait_closed()
        target.shutdown()
        target.server_close()
