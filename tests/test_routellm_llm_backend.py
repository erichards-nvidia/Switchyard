# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``RouteLLMLLMBackend`` — tier dispatch via metadata."""

from __future__ import annotations

from switchyard.lib.backends.backend_tier import BackendTier
from switchyard.lib.backends.routellm_llm_backend import (
    CTX_ROUTELLM_TIER,
    RouteLLMLLMBackend,
)
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.factories.routellm.factory import RouteLLMConfig
from switchyard.lib.proxy_context import ProxyContext


def _make_backend() -> RouteLLMLLMBackend:
    # Inner backends instantiate provider clients which read api_key
    # from env when unset; pass an explicit dummy key to keep tests
    # independent of the surrounding shell.
    cfg = RouteLLMConfig(
        strong=BackendTier(model="strong-model", api_key="test-strong"),
        weak=BackendTier(model="weak-model", api_key="test-weak"),
    )
    return RouteLLMLLMBackend(cfg)


def _request() -> OpenAIChatRequest:
    return OpenAIChatRequest({
        "model": "x",
        "messages": [{"role": "user", "content": "hi"}],
    })


class TestPickTier:
    def test_reads_strong_from_metadata(self):
        backend = _make_backend()
        ctx = ProxyContext()
        ctx.metadata[CTX_ROUTELLM_TIER] = "strong"
        assert backend._pick_tier(ctx, _request()) == "strong"

    def test_reads_weak_from_metadata(self):
        backend = _make_backend()
        ctx = ProxyContext()
        ctx.metadata[CTX_ROUTELLM_TIER] = "weak"
        assert backend._pick_tier(ctx, _request()) == "weak"

    def test_missing_metadata_defaults_to_strong(self):
        # Defensive — if RouteLLMRequestProcessor didn't run for some
        # reason we still serve traffic, biased toward quality.
        backend = _make_backend()
        ctx = ProxyContext()
        assert backend._pick_tier(ctx, _request()) == "strong"

    def test_invalid_metadata_defaults_to_strong(self):
        backend = _make_backend()
        ctx = ProxyContext()
        ctx.metadata[CTX_ROUTELLM_TIER] = "totally-bogus"
        assert backend._pick_tier(ctx, _request()) == "strong"

    def test_distinct_inner_backends_per_tier(self):
        # Each tier holds its own inner backend instance — strong and
        # weak must not share a client (different api_keys, base_urls
        # etc. would land at the same backend otherwise).
        backend = _make_backend()
        assert backend._backends["strong"] is not backend._backends["weak"]

    def test_models_dict_matches_config(self):
        backend = _make_backend()
        assert backend._models == {
            "strong": "strong-model",
            "weak": "weak-model",
        }


class TestBackendInit:
    def test_records_config(self):
        cfg = RouteLLMConfig(
            strong=BackendTier(model="s", api_key="test-s"),
            weak=BackendTier(model="w", api_key="test-w"),
            threshold=0.7,
            router_type="bert",
        )
        backend = RouteLLMLLMBackend(cfg)
        assert backend._config is cfg

    def test_handles_distinct_api_endpoints(self):
        # Tiers carry their own api_key / base_url. The multi-tier
        # backend builds independent inner backends from these.
        from switchyard.lib.backends.backend_tier import (
            BackendFormat,
        )

        cfg = RouteLLMConfig(
            strong=BackendTier(
                model="claude-opus",
                api_key="anthropic-key",
                base_url="https://a.b/v1",
                backend_format=BackendFormat.ANTHROPIC,
            ),
            weak=BackendTier(
                model="gpt-4o-mini",
                api_key="openai-key",
                base_url="https://c.d/v1",
                backend_format=BackendFormat.OPENAI,
            ),
        )
        backend = RouteLLMLLMBackend(cfg)
        # Smoke: no exceptions building tiers; both inner backends exist.
        assert "strong" in backend._backends
        assert "weak" in backend._backends


