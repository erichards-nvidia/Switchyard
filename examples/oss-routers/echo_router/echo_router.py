#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference Switchyard OSS-router plugin: always returns the same tier.

Switchyard runs this plugin as a subprocess and speaks JSON-RPC 2.0 over
stdio. This script implements just enough of the protocol to demonstrate
the contract end-to-end:

* ``handshake`` — declare protocol version + plugin name; refuse if
  the requested tier wasn't advertised by the proxy.
* ``route`` — return the configured tier on every request.

For a real router the only logic that needs to change is what's inside
:func:`handle_route` — the I/O and protocol boilerplate stay the same.

Direct invocation::

    python -u echo_router.py --tier weak

The ``-u`` flag is required when wired into Switchyard. Python buffers
stdout by default, so without ``-u`` each response sits in the plugin's
write buffer until it fills up — Switchyard's per-request timeout will
fire long before that. ``OSSRouterConfig.plugin_command`` should always
include ``-u`` (or the equivalent for non-Python plugins).

The configured plugin command for Switchyard looks like::

    plugin_command=["python", "-u", ".../echo_router.py", "--tier", "weak"]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

PROTOCOL_VERSION = 1
PLUGIN_NAME = "echo-router"
PLUGIN_VERSION = "0.1.0"

# Anything written to stderr is forwarded to the
# ``switchyard.plugin.echo-router`` logger so plugin diagnostics show
# up alongside Switchyard's own logs.
log = logging.getLogger("echo_router")
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")


def handle_handshake(params: dict[str, Any], *, configured_tier: str) -> dict[str, Any]:
    """Refuse the handshake when our configured tier isn't on offer."""
    available_tiers = params.get("available_tiers") or []
    if configured_tier not in available_tiers:
        raise PluginRequestError(
            code=-32001,
            message=(
                f"echo_router was configured to always return tier "
                f"{configured_tier!r}, but Switchyard only offered "
                f"{available_tiers!r}"
            ),
        )

    log.info(
        "echo_router: handshake (sy_protocol=%s tiers=%s configured=%s)",
        params.get("switchyard_protocol_version"),
        available_tiers,
        configured_tier,
    )
    return {
        "protocol_version": PROTOCOL_VERSION,
        "plugin_name": PLUGIN_NAME,
        "plugin_version": PLUGIN_VERSION,
    }


def handle_route(params: dict[str, Any], *, configured_tier: str) -> dict[str, Any]:
    """Return the configured tier on every request."""
    log.info(
        "echo_router: route request_id=%s tokens=%s tools=%s -> tier=%s",
        params.get("request_id"),
        (params.get("summary") or {}).get("input_token_estimate"),
        (params.get("summary") or {}).get("has_tool_use"),
        configured_tier,
    )
    return {"tier": configured_tier, "metadata": {"reason": "echo router default"}}


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 plumbing — generic; reuse this part verbatim in your own plugin.
# ---------------------------------------------------------------------------


class PluginRequestError(Exception):
    """Raised inside a handler to surface a JSON-RPC error envelope."""

    def __init__(self, *, code: int, message: str, data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


METHOD_NOT_FOUND = -32601
INTERNAL_ERROR = -32603


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        required=True,
        help="Tier label to return on every route request",
    )
    args = parser.parse_args(argv)

    handlers = {
        "handshake": lambda params: handle_handshake(params, configured_tier=args.tier),
        "route": lambda params: handle_route(params, configured_tier=args.tier),
    }

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        respond(line, handlers)

    return 0


def respond(line: str, handlers: dict[str, Any]) -> None:
    try:
        envelope = json.loads(line)
    except json.JSONDecodeError as exc:
        log.warning("echo_router: dropping non-JSON line: %s", exc)
        return

    if not isinstance(envelope, dict):
        log.warning("echo_router: dropping non-object envelope: %r", envelope)
        return

    request_id = envelope.get("id")
    method = envelope.get("method")
    params = envelope.get("params") or {}

    handler = handlers.get(method) if isinstance(method, str) else None
    if handler is None:
        write_error(request_id, code=METHOD_NOT_FOUND, message=f"Unknown method: {method!r}")
        return

    try:
        result = handler(params)
    except PluginRequestError as exc:
        write_error(request_id, code=exc.code, message=exc.message, data=exc.data)
    except Exception as exc:
        log.exception("echo_router: handler crashed")
        write_error(request_id, code=INTERNAL_ERROR, message=str(exc))
    else:
        write_result(request_id, result)


def write_result(request_id: Any, result: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}) + "\n")
    sys.stdout.flush()


def write_error(
    request_id: Any,
    *,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> None:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    sys.stdout.write(
        json.dumps({"jsonrpc": "2.0", "id": request_id, "error": error}) + "\n",
    )
    sys.stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())
