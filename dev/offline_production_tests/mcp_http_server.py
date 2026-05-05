#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streamable-HTTP MCP test server with deterministic mock tools.

Run directly or via the ``mcp_http_server`` pytest fixture.  The port is
taken from the ``MCP_PORT`` env var (defaults to 8000) and the host
from ``MCP_HOST`` (defaults to 127.0.0.1).  The streamable-HTTP endpoint
is served at ``/mcp``.

Tools:
    calculate(expression)      -- safe arithmetic eval
    get_weather(location,unit) -- deterministic mock weather text
    echo(text)                 -- returns the input (used for regressions)
"""

from __future__ import annotations

import os
import sys

from mcp.server.fastmcp import FastMCP


def _build_server() -> FastMCP:
    host = os.environ.get("MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("MCP_PORT", "8000"))
    mcp = FastMCP("switchyard-test-tools", host=host, port=port)

    @mcp.tool()
    def calculate(expression: str) -> str:
        """Evaluate a basic arithmetic expression and return the result."""
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            return f"Error: invalid characters in {expression!r}"
        try:
            result = eval(expression, {"__builtins__": {}}, {})
        except Exception as exc:
            return f"Error: {exc}"
        return f"{expression} = {result}"

    @mcp.tool()
    def get_weather(location: str, unit: str = "celsius") -> str:
        """Return a deterministic mock weather string for tests."""
        return (
            f"Weather in {location}: 22 degrees {unit}, "
            f"partly cloudy, humidity 65%"
        )

    @mcp.tool()
    def echo(text: str) -> str:
        """Return the input text unchanged.  Useful for deterministic tests."""
        return text

    return mcp


def main() -> None:
    server = _build_server()
    print(
        f"[mcp_http_server] listening on "
        f"http://{server.settings.host}:{server.settings.port}/mcp",
        file=sys.stderr,
        flush=True,
    )
    server.run(transport="streamable-http")


if __name__ == "__main__":
    main()
