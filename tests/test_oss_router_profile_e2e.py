# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end smoke test: real ``echo_router`` subprocess routes through a profile.

Verifies that the example plugin checked in under ``examples/oss-routers/``
plus the OSS-router profile actually agree on the wire protocol — not
through unit-test mocks but by running the example plugin as a real
subprocess and observing that the request rewrite + tier metadata land.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.processors.plugin_routing_request_processor import (
    CTX_OSS_ROUTER_TIER,
    PluginRoutingRequestProcessor,
)
from switchyard.lib.profiles import OSSRouterProfileConfig, ProfileSwitchyard
from switchyard.lib.profiles.oss_router import OSSRouterConfig, OSSRouterTier
from switchyard.lib.proxy_context import ProxyContext
from switchyard_rust.core import ChatRequest

ECHO_ROUTER = (
    Path(__file__).resolve().parent.parent
    / "examples" / "oss-routers" / "echo_router" / "echo_router.py"
)


def _config(tier_label: str) -> OSSRouterConfig:
    return OSSRouterConfig(
        plugin_command=[sys.executable, "-u", str(ECHO_ROUTER), "--tier", tier_label],
        tiers=(
            OSSRouterTier(label="strong", tier=LlmTarget(
                id="strong",
                model="strong/model",
                format=BackendFormat.OPENAI,
                api_key="k",
                base_url="https://example/v1",
            )),
            OSSRouterTier(label="weak", tier=LlmTarget(
                id="weak",
                model="weak/model",
                format=BackendFormat.OPENAI,
                api_key="k",
                base_url="https://example/v1",
            )),
        ),
        fallback_target_on_evict="strong",
    )


@pytest.mark.skipif(not ECHO_ROUTER.exists(), reason="echo_router example not present")
async def test_echo_router_routes_through_profile() -> None:
    switchyard = ProfileSwitchyard(
        OSSRouterProfileConfig.from_config(_config("weak")).build()
    )

    # Find and start the plugin processor by walking iter_components —
    # the rest of the chain doesn't need a real upstream because we
    # only run process(), not call().
    proc = next(
        c for c in switchyard.iter_components()
        if isinstance(c, PluginRoutingRequestProcessor)
    )
    await proc.startup()
    try:
        ctx = ProxyContext()
        request = ChatRequest.openai_chat(body={
            "model": "ignored-by-processor",
            "messages": [{"role": "user", "content": "hello"}],
        })
        result = await proc.process(ctx, request)

        assert result.body["model"] == "weak/model"
        assert ctx.metadata[CTX_OSS_ROUTER_TIER] == "weak"
    finally:
        await proc.shutdown()


@pytest.mark.skipif(not ECHO_ROUTER.exists(), reason="echo_router example not present")
async def test_echo_router_rejects_handshake_when_tier_unavailable() -> None:
    """The example plugin refuses the handshake if its configured tier
    isn't on offer — proves the handshake-rejection error path is wired."""
    from switchyard.lib.plugin import PluginHandshakeError

    config = _config("ULTRA")  # tier label that isn't in the chain config
    switchyard = ProfileSwitchyard(
        OSSRouterProfileConfig.from_config(config).build()
    )

    proc = next(
        c for c in switchyard.iter_components()
        if isinstance(c, PluginRoutingRequestProcessor)
    )
    with pytest.raises(PluginHandshakeError, match="rejected handshake"):
        await proc.startup()
