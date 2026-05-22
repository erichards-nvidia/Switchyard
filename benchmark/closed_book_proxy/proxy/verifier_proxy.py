# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifier-only forward proxy for closed-book Harbor tasks.

The agent container is intentionally on an internal Docker network. During the
agent phase it can only reach the closed-book mitmproxy on port 3128. During
verification, Harbor injects an authenticated proxy URL for this server on port
3129 so graders can fetch test dependencies without giving the agent raw egress.
"""

from __future__ import annotations

import asyncio
import base64
import os
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit

MAX_HEADER_BYTES = 64 * 1024
BUFFER_SIZE = 64 * 1024


@dataclass(frozen=True)
class RequestHead:
    method: str
    target: str
    version: str
    headers: list[tuple[str, str]]
    rest: bytes


def _expected_authorization() -> str | None:
    token = os.environ.get("VERIFIER_PROXY_TOKEN", "").strip()
    if not token:
        return None
    raw = f"verifier:{token}".encode()
    return "Basic " + base64.b64encode(raw).decode()


def _response(status: str, body: str = "") -> bytes:
    payload = body.encode()
    return (
        f"HTTP/1.1 {status}\r\n"
        f"content-length: {len(payload)}\r\n"
        "connection: close\r\n"
        "\r\n"
    ).encode() + payload


async def _read_head(reader: asyncio.StreamReader) -> RequestHead | None:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = await reader.read(4096)
        if not chunk:
            return None
        data += chunk
        if len(data) > MAX_HEADER_BYTES:
            raise ValueError("request headers too large")

    head, rest = data.split(b"\r\n\r\n", 1)
    lines = head.decode("iso-8859-1").split("\r\n")
    method, target, version = lines[0].split(" ", 2)
    headers: list[tuple[str, str]] = []
    for line in lines[1:]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        headers.append((key.strip(), value.strip()))
    return RequestHead(method=method.upper(), target=target, version=version, headers=headers, rest=rest)


def _header_value(headers: list[tuple[str, str]], name: str) -> str:
    name = name.lower()
    for key, value in headers:
        if key.lower() == name:
            return value
    return ""


def _authorized(headers: list[tuple[str, str]]) -> bool:
    expected = _expected_authorization()
    return expected is not None and _header_value(headers, "proxy-authorization") == expected


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while chunk := await reader.read(BUFFER_SIZE):
            writer.write(chunk)
            await writer.drain()
    finally:
        writer.close()


def _split_host_port(target: str, default_port: int) -> tuple[str, int]:
    if target.startswith("[") and "]" in target:
        host, _, remainder = target[1:].partition("]")
        port = int(remainder[1:]) if remainder.startswith(":") else default_port
        return host, port
    host, sep, port = target.rpartition(":")
    if sep and port.isdigit():
        return host, int(port)
    return target, default_port


async def _handle_connect(
    head: RequestHead,
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
) -> None:
    host, port = _split_host_port(head.target, 443)
    upstream_reader, upstream_writer = await asyncio.open_connection(
        host,
        port,
        family=socket.AF_INET,
    )
    client_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
    await client_writer.drain()
    await asyncio.gather(
        _pipe(client_reader, upstream_writer),
        _pipe(upstream_reader, client_writer),
        return_exceptions=True,
    )


async def _handle_http(head: RequestHead, client_writer: asyncio.StreamWriter) -> None:
    parsed = urlsplit(head.target)
    if not parsed.hostname:
        host_header = _header_value(head.headers, "host")
        if not host_header:
            client_writer.write(_response("400 Bad Request", "missing Host header\n"))
            return
        host, port = _split_host_port(host_header, 80)
        path = head.target
    else:
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path += f"?{parsed.query}"

    upstream_reader, upstream_writer = await asyncio.open_connection(
        host,
        port,
        family=socket.AF_INET,
    )
    upstream_writer.write(f"{head.method} {path} {head.version}\r\n".encode())
    for key, value in head.headers:
        if key.lower() in {"proxy-authorization", "proxy-connection"}:
            continue
        upstream_writer.write(f"{key}: {value}\r\n".encode("iso-8859-1"))
    upstream_writer.write(b"\r\n")
    if head.rest:
        upstream_writer.write(head.rest)
    await upstream_writer.drain()

    try:
        while chunk := await upstream_reader.read(BUFFER_SIZE):
            client_writer.write(chunk)
            await client_writer.drain()
    finally:
        upstream_writer.close()
        client_writer.close()


async def _handle_client(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    try:
        head = await _read_head(reader)
        if head is None:
            return
        if not _authorized(head.headers):
            writer.write(
                b"HTTP/1.1 407 Proxy Authentication Required\r\n"
                b'proxy-authenticate: Basic realm="switchyard-verifier"\r\n'
                b"content-length: 0\r\n"
                b"connection: close\r\n"
                b"\r\n"
            )
            await writer.drain()
            return
        if head.method == "CONNECT":
            await _handle_connect(head, reader, writer)
        else:
            await _handle_http(head, writer)
    except Exception as exc:
        writer.write(_response("502 Bad Gateway", f"{exc}\n"))
        await writer.drain()
    finally:
        writer.close()


async def _main() -> None:
    host = os.environ.get("VERIFIER_PROXY_HOST", "0.0.0.0")
    port = int(os.environ.get("VERIFIER_PROXY_PORT", "3129"))
    server = await asyncio.start_server(_handle_client, host, port)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(_main())
