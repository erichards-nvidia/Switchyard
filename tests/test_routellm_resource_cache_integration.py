# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration test: ``RouteLLMRequestProcessor`` shares classifier weights via ``ResourceCache``.

Two processors configured with the same ``router_type`` + ``classifier_model``
must reuse one in-memory copy. The cache is refcounted: the loader runs
exactly once across both startups, both shutdowns are needed before the
unloader runs, and only then is the entry evicted.

Uses a tiny CPU "classifier" stand-in (a Python object with a
``calculate_strong_win_rate`` method) to keep the test fast and portable.
The sharing semantics are entirely a property of ``ResourceCache`` —
this test exercises the full processor lifecycle (startup → process →
shutdown) end-to-end without network or GPU.
"""

from __future__ import annotations

from typing import Any

from switchyard.lib.backends.backend_tier import BackendTier
from switchyard.lib.backends.routellm_llm_backend import (
    CTX_ROUTELLM_TIER,
)
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.factories.routellm.factory import RouteLLMConfig
from switchyard.lib.processors import routellm_request_processor
from switchyard.lib.processors.routellm_request_processor import (
    RouteLLMRequestProcessor,
)
from switchyard.lib.proxy_context import ProxyContext


class TinyCPUClassifier:
    """Length-based score: long prompts → strong, short → weak.

    Stand-in for a routellm router. Scores deterministically so tests
    don't need GPU / model weights, while exercising the same
    ``calculate_strong_win_rate(prompt) -> float`` contract.
    """

    def __init__(self) -> None:
        self.calls = 0

    def calculate_strong_win_rate(self, prompt: str) -> float:
        self.calls += 1
        # Saturating linear ramp: 100 chars → 1.0.
        return min(1.0, len(prompt) / 100.0)


class _SharedFakeProcessor(RouteLLMRequestProcessor):
    """Test subclass: load returns a shared ``TinyCPUClassifier`` and counts loads."""

    load_count = 0
    unload_count = 0
    last_loaded: TinyCPUClassifier | None = None

    async def _load_classifier(self) -> Any:
        type(self).load_count += 1
        instance = TinyCPUClassifier()
        type(self).last_loaded = instance
        return instance

    async def _unload_classifier(self, value: Any) -> None:  # noqa: ARG002
        type(self).unload_count += 1


def _config(classifier_model: str = "tiny-cpu", router_type: str = "fake") -> RouteLLMConfig:
    return RouteLLMConfig(
        strong=BackendTier(model="strong-model"),
        weak=BackendTier(model="weak-model"),
        threshold=0.5,
        router_type=router_type,
        classifier_model=classifier_model,
    )


def _request(text: str) -> OpenAIChatRequest:
    return OpenAIChatRequest({
        "model": "x",
        "messages": [{"role": "user", "content": text}],
    })


class TestResourceCacheSharing:
    def setup_method(self) -> None:
        # Reset both the test-subclass counters and the process-wide
        # cache so each test starts from a clean slate.
        _SharedFakeProcessor.load_count = 0
        _SharedFakeProcessor.unload_count = 0
        _SharedFakeProcessor.last_loaded = None
        # The cache is a module-level singleton; replace it with a
        # fresh one so other tests in the suite don't pollute state.
        from switchyard.lib.resource_cache import ResourceCache

        routellm_request_processor._classifier_cache = ResourceCache()

    async def test_two_processors_same_key_share_classifier(self):
        cfg = _config()
        a = _SharedFakeProcessor(cfg)
        b = _SharedFakeProcessor(cfg)

        await a.startup()
        await b.startup()

        # Loader ran once across two startups → refcount-2 share.
        assert _SharedFakeProcessor.load_count == 1
        assert a._classifier is b._classifier
        assert a._classifier is _SharedFakeProcessor.last_loaded

        # Both processors actually use the same instance for scoring.
        ctx_a = ProxyContext()
        ctx_b = ProxyContext()
        await a.process(ctx_a, _request("a" * 200))   # long → strong
        await b.process(ctx_b, _request("hello"))      # short → weak
        assert ctx_a.metadata[CTX_ROUTELLM_TIER] == "strong"
        assert ctx_b.metadata[CTX_ROUTELLM_TIER] == "weak"
        assert _SharedFakeProcessor.last_loaded is not None
        assert _SharedFakeProcessor.last_loaded.calls == 2

    async def test_unload_only_after_last_release(self):
        cfg = _config()
        a = _SharedFakeProcessor(cfg)
        b = _SharedFakeProcessor(cfg)

        await a.startup()
        await b.startup()

        # First release decrements refcount but does NOT unload.
        await a.shutdown()
        assert _SharedFakeProcessor.unload_count == 0
        # Second release drops the count to zero — entry evicts now.
        await b.shutdown()
        assert _SharedFakeProcessor.unload_count == 1

    async def test_different_keys_load_independently(self):
        cfg_x = _config(classifier_model="model-x")
        cfg_y = _config(classifier_model="model-y")
        x = _SharedFakeProcessor(cfg_x)
        y = _SharedFakeProcessor(cfg_y)

        await x.startup()
        await y.startup()

        assert _SharedFakeProcessor.load_count == 2
        assert x._classifier is not y._classifier

    async def test_router_type_part_of_cache_key(self):
        # Same classifier_model but different router_type → independent
        # entries (matches the documented cache-key shape).
        cfg_a = _config(router_type="mf")
        cfg_b = _config(router_type="bert")
        a = _SharedFakeProcessor(cfg_a)
        b = _SharedFakeProcessor(cfg_b)

        await a.startup()
        await b.startup()
        assert _SharedFakeProcessor.load_count == 2
        assert a._classifier is not b._classifier

    async def test_re_acquire_after_full_eviction(self):
        # After the entry evicts, a fresh acquire reloads — proves the
        # cache doesn't strand a dead reference.
        cfg = _config()
        a = _SharedFakeProcessor(cfg)
        await a.startup()
        first = a._classifier
        await a.shutdown()
        assert _SharedFakeProcessor.unload_count == 1

        b = _SharedFakeProcessor(cfg)
        await b.startup()
        second = b._classifier
        assert _SharedFakeProcessor.load_count == 2
        assert second is not first
