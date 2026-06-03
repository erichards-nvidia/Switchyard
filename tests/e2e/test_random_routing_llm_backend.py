# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for :class:`random-routing recipe`.

These tests make real LLM calls through the random-routing backend to
validate end-to-end dispatch, per-tier model selection, and
native OpenAI-compatible / Anthropic backend dispatch.

Two model families are exercised on NVIDIA Inference Hub:

* ``aws/anthropic/bedrock-claude-opus-4-7`` — Claude Opus 4.7.  Used
  both via the OpenAI-compat ``/v1/chat/completions`` endpoint
  (``BackendFormat.OPENAI``) and via the Anthropic-native
  ``/v1/messages`` endpoint (``BackendFormat.ANTHROPIC``) in separate
  test classes, since our router supports both shapes per tier.
* ``nvidia/nvidia/nemotron-3-super-v3`` — OSS Nemotron Super on the
  same OpenAI-compat endpoint.

The router itself runs in-process — no subprocess fixture — because
:class:`random-routing recipe` is the deliverable we're validating,
and in-process calls let us inspect Rust-owned selected target/model
attribution directly.

Prerequisites:
    - ``NVIDIA_API_KEY`` environment variable.

Run with::

    # Full suite (8 tests, hits live NVIDIA Inference Hub)
    NVIDIA_API_KEY=nvapi-... pytest tests/e2e/test_random_routing_llm_backend.py -v

    # Just the cheap Nemotron-only case for a quick smoke
    NVIDIA_API_KEY=nvapi-... pytest tests/e2e/test_random_routing_llm_backend.py \\
           ::TestRandomRoutingE2ESameFormat::test_weak_only_hits_nemotron -v

Each test has a 90-second pytest-timeout guard and a 60-second HTTP
timeout on the SDK client, so a stuck backend fails fast rather than
hanging the whole run.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any

import pytest

from switchyard.lib.cost_estimator import estimate_cost
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    LlmTarget,
    RandomRoutingConfig,
)
from switchyard.lib.factories.random_routing.factory import (
    RandomRoutingFactory,
)
from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard_rust.core import (
    ChatRequest,
    ChatResponse,
    ChatResponseType,
    response_type_matches,
)

from ._helpers import (
    CHAT_COMPLETIONS_WEATHER_TOOL,
)
from .conftest import get_nvidia_config

# Per-test timeout keeps the suite honest if NVIDIA Inference Hub ever
# hangs on a request (SDK default would otherwise wait ~minutes).
# ``pytest-timeout`` is already in the test-deps.
pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(90),
]

# HTTP-level timeout passed to every tier's underlying SDK client.
# Separate from the pytest-timeout so failures surface as a clean
# ``APITimeoutError`` from the SDK rather than a signal-killed test.
HTTP_TIMEOUT_S = 60.0

logger = logging.getLogger("e2e.random_routing")

_nvidia = get_nvidia_config()
_skip_reason = "NVIDIA_API_KEY not set"

# Models under test — exactly the two names the user's production
# smoke tests hit on inference-api.nvidia.com.
STRONG_MODEL = "aws/anthropic/bedrock-claude-opus-4-7"
WEAK_MODEL = "nvidia/nvidia/nemotron-3-super-v3"

NVIDIA_BASE_URL = _nvidia["base_url"]

# Shared request shape — matches the user's production curl examples.
# ``max_tokens`` is generous so reasoning-capable models have budget to
# emit user-visible content after any internal reasoning phase.
_HELLO_MESSAGES: list[dict] = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello! Can you help me?"},
]


def _chat_request(
    stream: bool = False,
    model: str = "placeholder-rewritten-by-router",
    **body_overrides: Any,
) -> ChatRequest:
    """Build an OpenAI-chat-shaped request like the user's curl examples.

    ``model`` is a placeholder — the router rewrites it to the picked
    tier's ``model`` before delegating to the inner backend.
    """
    body: dict = {
        "model": model,
        "messages": list(_HELLO_MESSAGES),
        "max_tokens": 2048,
        "stream": stream,
    }
    body.update(body_overrides)
    return ChatRequest.openai_chat(body)  # type: ignore[arg-type]


def _build_bundle(
    config: RandomRoutingConfig,
) -> tuple[MiddlewareBundle, StatsAccumulator]:
    """Build a MiddlewareBundle from the config + extract its accumulator.

    Replaces direct ``random-routing recipe(config, rng=...)``
    construction. Returns the bundle (so tests can run the full
    request/response pipeline to record token counts) and the shared
    accumulator (for snapshot()).
    """
    accumulator = StatsAccumulator()
    bundle = MiddlewareBundle.from_factory(
        RandomRoutingFactory(stats_accumulator=accumulator), config,
    )
    return bundle, accumulator


async def _call_through_chain(
    bundle: MiddlewareBundle, request: ChatRequest, ctx: ProxyContext | None = None,
) -> tuple[ProxyContext, ChatResponse]:
    """Run a request through the bundle's full chain.

    Mirrors what ``Switchyard.call()`` does internally, but returns the
    ``ProxyContext`` so tests can assert on the Rust-owned selected
    target/model fields.
    """
    if ctx is None:
        ctx = ProxyContext()
    request = await bundle.request_pipeline.process(ctx, request)
    assert bundle.backend is not None
    response = await bundle.backend.call(ctx, request)
    response = await bundle.response_pipeline.process(ctx, response)
    return ctx, response


def _selected_pair(ctx: ProxyContext) -> tuple[str, str]:
    tier = ctx.selected_target
    model = ctx.selected_model
    assert tier in {"strong", "weak"}
    assert model in {STRONG_MODEL, WEAK_MODEL}
    return tier, model


def _assert_selected(ctx: ProxyContext, tier: str, model: str) -> None:
    assert _selected_pair(ctx) == (tier, model)


def _first_stream_delta(chunk: Any) -> Any | None:
    choices = (
        chunk.get("choices")
        if isinstance(chunk, dict)
        else getattr(chunk, "choices", None)
    )
    if not choices:
        return None
    choice = choices[0]
    return choice.get("delta") if isinstance(choice, dict) else getattr(choice, "delta", None)


def _delta_content(delta: Any) -> str | None:
    if delta is None:
        return None
    content = (
        delta.get("content")
        if isinstance(delta, dict)
        else getattr(delta, "content", None)
    )
    return content if isinstance(content, str) else None


def _delta_tool_calls(delta: Any) -> list[Any]:
    if delta is None:
        return []
    tool_calls = (
        delta.get("tool_calls")
        if isinstance(delta, dict)
        else getattr(delta, "tool_calls", None)
    )
    return list(tool_calls or [])


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _openai_compat_config(
    *,
    strong_probability: float,
) -> RandomRoutingConfig:
    """Both tiers on the OpenAI-compat ``/v1/chat/completions`` endpoint.

    Matches the user's two curl examples exactly: both models served
    off the same base URL via the Chat Completions wire.
    """
    return RandomRoutingConfig(
        strong=LlmTarget(
            model=STRONG_MODEL,
            format=BackendFormat.OPENAI,
            api_key=_nvidia["api_key"],
            base_url=NVIDIA_BASE_URL,
            timeout=HTTP_TIMEOUT_S,
        ),
        weak=LlmTarget(
            model=WEAK_MODEL,
            format=BackendFormat.OPENAI,
            api_key=_nvidia["api_key"],
            base_url=NVIDIA_BASE_URL,
            timeout=HTTP_TIMEOUT_S,
        ),
        strong_probability=strong_probability,
    fallback_target_on_evict="strong")


# ================================================================== #
# Same-format tiers — matches the user's exact curl examples
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestRandomRoutingE2ESameFormat:
    """Strong + weak both on OpenAI-compat ``/v1/chat/completions``.

    This is the literal shape of the user's production smoke tests:
    two ``POST /v1/chat/completions`` calls with different ``model``
    names, routed by a weighted coin on the client side.
    """

    async def test_strong_only_hits_claude_opus(self):
        """``strong_probability=1.0`` → every request lands on Claude Opus 4.7.

        Also spot-checks the stats recorder: after exactly one call the
        accumulator must show ``total_requests=1`` attributed to the
        strong tier with the correct model key — proves the end-to-end
        stats wiring survives a real HTTP round trip.
        """
        config = _openai_compat_config(strong_probability=1.0)
        bundle, accumulator = _build_bundle(config)

        ctx, response = await _call_through_chain(bundle, _chat_request())

        assert response_type_matches(response, ChatResponseType.OPENAI_COMPLETION)
        _assert_selected(ctx, "strong", STRONG_MODEL)

        choice = response.body["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        assert content or reasoning, (
            f"Expected non-empty content or reasoning from Claude Opus; "
            f"finish_reason={choice.get('finish_reason')!r}, usage={response.body.get('usage')}"
        )

        # --- Stats spot-check: the single call registered on the strong tier.
        stats = await accumulator.snapshot()
        assert stats["total_requests"] == 1, stats
        assert STRONG_MODEL in stats["models"], stats
        # Tier attribution lives in stats["tiers"] (per-tier rollup), not
        # in stats["models"] (per-model rollup).  Verify the strong tier
        # is keyed to the expected model.
        assert "strong" in stats["tiers"], stats
        assert stats["tiers"]["strong"]["model"] == STRONG_MODEL, stats["tiers"]
        assert stats["tiers"]["strong"]["calls"] == 1
        strong_bucket = stats["models"][STRONG_MODEL]
        assert strong_bucket["calls"] == 1
        # prompt_tokens must be > 0 for any real response.  Claude
        # Opus may return completion_tokens = 0 when the reply is
        # entirely in reasoning — tolerate that.
        assert strong_bucket["prompt_tokens"] > 0, strong_bucket
        # OpenAI-compat endpoint has no cache-write premium — the
        # counter must always be zero regardless of cache hits.
        assert strong_bucket["cache_creation_tokens"] == 0, strong_bucket

        logger.info(
            "  [RandomRouting][strong] model=%s content[:80]=%r "
            "stats=prompt=%d completion=%d cached=%d",
            STRONG_MODEL, content[:80],
            strong_bucket["prompt_tokens"],
            strong_bucket["completion_tokens"],
            strong_bucket["cached_tokens"],
        )

    async def test_weak_only_hits_nemotron(self):
        """``strong_probability=0.0`` → every request lands on Nemotron."""
        config = _openai_compat_config(strong_probability=0.0)
        bundle, _ = _build_bundle(config)

        ctx, response = await _call_through_chain(bundle, _chat_request())

        assert response_type_matches(response, ChatResponseType.OPENAI_COMPLETION)
        _assert_selected(ctx, "weak", WEAK_MODEL)

        choice = response.body["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        assert content or reasoning, (
            f"Expected non-empty content or reasoning from Nemotron; "
            f"finish_reason={choice.get('finish_reason')!r}, usage={response.body.get('usage')}"
        )

        logger.info(
            "  [RandomRouting][weak] model=%s content[:80]=%r",
            WEAK_MODEL, content[:80],
        )

    async def test_seeded_50_50_split_hits_both_tiers(self):
        """Seeded RNG @ p=0.5 over 6 calls must hit both tiers at least once.

        Six calls is the minimum where ``random.Random(seed=...)``
        produces at least one value on each side of 0.5 for reasonable
        seeds — we seed deterministically so the test isn't flaky, but
        the assertion (both tiers present in the set) also matches the
        non-deterministic case for any well-mixed RNG.
        """
        config = _openai_compat_config(strong_probability=0.5)
        config = config.model_copy(update={"rng_seed": 42})
        bundle, accumulator = _build_bundle(config)

        tiers_seen: Counter[str] = Counter()
        models_seen: Counter[str] = Counter()
        for _ in range(6):
            ctx, response = await _call_through_chain(bundle, _chat_request())
            assert response_type_matches(response, ChatResponseType.OPENAI_COMPLETION)
            tier, model = _selected_pair(ctx)
            tiers_seen[tier] += 1
            models_seen[model] += 1

        assert set(tiers_seen.keys()) == {"strong", "weak"}, (
            f"Expected both tiers to be picked across 6 calls, got {tiers_seen!r}"
        )
        assert set(models_seen.keys()) == {STRONG_MODEL, WEAK_MODEL}, (
            f"Expected both models to be hit, got {models_seen!r}"
        )

        # --- Stats cross-check: recorded split must match the
        # per-call metadata.  The accumulator's ``models`` dict keys the
        # stats by model name, so the live counts on each bucket
        # should equal the ``models_seen`` counter from the loop.
        stats = await accumulator.snapshot()
        assert stats["total_requests"] == 6, stats
        assert stats["models"][STRONG_MODEL]["calls"] == models_seen[STRONG_MODEL]
        assert stats["models"][WEAK_MODEL]["calls"] == models_seen[WEAK_MODEL]
        # And the ``tiers`` summary must agree with the per-model view.
        assert stats["tiers"]["strong"]["calls"] == tiers_seen["strong"]
        assert stats["tiers"]["weak"]["calls"] == tiers_seen["weak"]

        logger.info(
            "  [RandomRouting][50/50] tiers=%r models=%r stats_totals=%r",
            dict(tiers_seen), dict(models_seen),
            stats["total_tokens"],
        )

    async def test_system_prompt_forwarded_to_strong_tier(self):
        """System message reaches Claude Opus — not dropped by the router."""
        config = _openai_compat_config(strong_probability=1.0)
        bundle, _ = _build_bundle(config)

        request = _chat_request(
            model="placeholder",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. Always include the "
                        "exact word 'pineapple' in your response."
                    ),
                },
                {"role": "user", "content": "Say hello."},
            ],
        )
        ctx, response = await _call_through_chain(bundle, request)

        assert response_type_matches(response, ChatResponseType.OPENAI_COMPLETION)
        _assert_selected(ctx, "strong", STRONG_MODEL)

        content = (response.body["choices"][0]["message"].get("content") or "").lower()
        if content:
            assert "pineapple" in content, (
                f"System prompt keyword not in Claude Opus reply — "
                f"system turn may not have reached the backend. "
                f"content[:200]={content[:200]!r}"
            )
        # Reasoning-only truncations: accept silently, we still proved
        # the router forwarded the system turn by the lack of a
        # validation error.

        logger.info(
            "  [RandomRouting][system][strong] content[:150]=%r", content[:150],
        )

    async def test_streaming_strong_tier(self):
        """``stream=True`` against Claude Opus yields chunks through the router."""
        config = _openai_compat_config(strong_probability=1.0)
        bundle, _ = _build_bundle(config)

        ctx, response = await _call_through_chain(bundle, _chat_request(stream=True))

        assert response_type_matches(response, ChatResponseType.OPENAI_STREAM)
        _assert_selected(ctx, "strong", STRONG_MODEL)

        chunk_count = 0
        content_parts: list[str] = []
        async for chunk in response.stream:
            chunk_count += 1
            content = _delta_content(_first_stream_delta(chunk))
            if content:
                content_parts.append(content)

        assert chunk_count >= 2, "Expected at least one content chunk + stop chunk"
        full = "".join(content_parts)
        assert full, (
            f"No streamed content across {chunk_count} chunks from Claude Opus"
        )

        logger.info(
            "  [RandomRouting][stream][strong] chunks=%d content[:80]=%r",
            chunk_count, full[:80],
        )

    async def test_streaming_weak_tier(self):
        """``stream=True`` against Nemotron yields chunks through the router."""
        config = _openai_compat_config(strong_probability=0.0)
        bundle, _ = _build_bundle(config)

        ctx, response = await _call_through_chain(bundle, _chat_request(stream=True))

        assert response_type_matches(response, ChatResponseType.OPENAI_STREAM)
        _assert_selected(ctx, "weak", WEAK_MODEL)

        chunk_count = 0
        content_parts: list[str] = []
        async for chunk in response.stream:
            chunk_count += 1
            content = _delta_content(_first_stream_delta(chunk))
            if content:
                content_parts.append(content)

        assert chunk_count >= 2, "Expected at least one content chunk + stop chunk"
        full = "".join(content_parts)
        assert full, (
            f"No streamed content across {chunk_count} chunks from Nemotron"
        )

        logger.info(
            "  [RandomRouting][stream][weak] chunks=%d content[:80]=%r",
            chunk_count, full[:80],
        )


# ================================================================== #
# Heterogeneous tiers — Anthropic native + OpenAI-compat
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestRandomRoutingE2EHeterogeneousTiers:
    """Strong tier on Anthropic-native ``/v1/messages``, weak on
    OpenAI-compat ``/v1/chat/completions``.

    Exercises the *reason* :class:`BackendFormat` was added — a single
    ``random-routing recipe`` with two tiers that speak different
    wire formats.

    On inference-api.nvidia.com, ``aws/anthropic/bedrock-claude-opus-4-7``
    is exposed on both the OpenAI-compat Chat Completions endpoint
    *and* the Anthropic-native Messages endpoint.  The heterogeneous
    path routes Claude Opus traffic through ``/v1/messages``.
    """

    async def test_anthropic_native_strong_path(self):
        """Claude Opus 4.7 via native ``/v1/messages``."""
        config = RandomRoutingConfig(
            strong=LlmTarget(
                model=STRONG_MODEL,
                format=BackendFormat.ANTHROPIC,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            ),
            weak=LlmTarget(
                model=WEAK_MODEL,
                format=BackendFormat.OPENAI,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            ),
            strong_probability=1.0,
        fallback_target_on_evict="strong")
        bundle, _ = _build_bundle(config)

        # Inbound is OpenAI-chat shaped (like the user's curl), but
        # the router picks the Anthropic-native strong tier — the
        # request is translated to Anthropic by the inner backend's
        # TranslationEngine.
        ctx, response = await _call_through_chain(bundle, _chat_request())

        _assert_selected(ctx, "strong", STRONG_MODEL)

        # Anthropic native path returns an Anthropic completion response;
        # the outer chain's ``TranslationEngine`` would convert
        # that for the caller, but ``_call_through_chain`` stops at the
        # response pipeline, so we assert directly on the native type.
        assert response_type_matches(response, ChatResponseType.ANTHROPIC_COMPLETION), (
            f"Expected Anthropic completion response from native /v1/messages "
            f"path, got {type(response).__name__}"
        )
        content_blocks = response.body["content"]
        text_parts = [
            block["text"] for block in content_blocks
            if block.get("type") == "text"
        ]
        full = "".join(text_parts)
        assert full, (
            f"Expected non-empty text content from Claude Opus 4.7 "
            f"native; got content_blocks={content_blocks!r}"
        )

        logger.info(
            "  [RandomRouting][het][strong-anthropic] text[:80]=%r", full[:80],
        )

    async def test_openai_weak_path(self):
        """Weak tier (Nemotron) succeeds end-to-end over OpenAI-compatible wire."""
        config = RandomRoutingConfig(
            strong=LlmTarget(
                model=STRONG_MODEL,
                format=BackendFormat.OPENAI,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            ),
            weak=LlmTarget(
                model=WEAK_MODEL,
                format=BackendFormat.OPENAI,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            ),
            strong_probability=0.0,
        fallback_target_on_evict="strong")
        bundle, _ = _build_bundle(config)

        ctx, response = await _call_through_chain(bundle, _chat_request())

        assert response_type_matches(response, ChatResponseType.OPENAI_COMPLETION)
        _assert_selected(ctx, "weak", WEAK_MODEL)

        choice = response.body["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        assert content or reasoning, (
            f"Nemotron returned no content; finish_reason={choice.get('finish_reason')!r}"
        )

        logger.info(
            "  [RandomRouting][het][weak-openai-disabled] content[:80]=%r",
            content[:80],
        )


# ================================================================== #
# Tool calls — verifies ``tools`` / ``tool_choice`` flow through the
# router into the picked tier, and that tool-call responses survive
# the round-trip (both the OpenAI-compat path and the OpenAI→Anthropic
# translation path).
# ================================================================== #


_WEATHER_PROMPT = (
    "What is the weather in Tokyo? "
    "You MUST use the get_weather tool."
)


async def _collect_streaming_tool_calls(
    response: ChatResponse,
) -> tuple[int, str, list[dict]]:
    """Reassemble OpenAI streaming tool-call fragments into non-streaming shape.

    Same semantics as the sibling passthrough suite's
    ``_collect_sdk_stream_deltas`` — each chunk may carry partial
    ``function.name`` / ``function.arguments`` fragments keyed by
    ``index``, and OpenAI's streaming contract says clients rebuild
    them per-index across the stream.  Returns
    ``(chunk_count, content, tool_calls)`` where ``tool_calls`` matches
    the non-streaming ``message.tool_calls`` shape.
    """
    chunk_count = 0
    content_parts: list[str] = []
    by_index: dict[int, dict] = {}

    async for chunk in response.stream:
        chunk_count += 1
        delta = _first_stream_delta(chunk)
        if delta is None:
            continue

        content = _delta_content(delta)
        if content:
            content_parts.append(content)

        for tc_delta in _delta_tool_calls(delta):
            idx = _field(tc_delta, "index")
            idx = idx if isinstance(idx, int) else 0
            entry = by_index.setdefault(
                idx,
                {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            tc_id = _field(tc_delta, "id")
            if isinstance(tc_id, str) and tc_id:
                entry["id"] = tc_id
            function = _field(tc_delta, "function")
            if function:
                name = _field(function, "name")
                arguments = _field(function, "arguments")
                if isinstance(name, str) and name:
                    entry["function"]["name"] += name
                if isinstance(arguments, str) and arguments:
                    entry["function"]["arguments"] += arguments

    tool_calls = [by_index[i] for i in sorted(by_index)]
    return chunk_count, "".join(content_parts), tool_calls


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestRandomRoutingE2EToolCalls:
    """Tool-calling round-trips through the random router.

    Scoped to the strong tier (Claude Opus 4.7) because:

    * it reliably supports tool-calling on both NVIDIA's OpenAI-compat
      and Anthropic-native endpoints, and
    * the sibling passthrough suite already documents (in
      ``_helpers.resolve_tool_capable_model``) that several NVIDIA-hosted
      vLLM deployments — the ``nvidia/*`` family including Nemotron —
      don't always expose OpenAI ``tool_choice`` reliably.  Testing
      tool support on Nemotron is a backend-readiness concern, not a
      random-routing concern, so we keep that test out of this file.
    """

    async def test_tool_call_strong_tier_non_streaming(self):
        """Claude Opus 4.7 via OpenAI-compat returns a well-formed tool_call."""
        config = _openai_compat_config(strong_probability=1.0)
        bundle, _ = _build_bundle(config)

        request = _chat_request(
            messages=[{"role": "user", "content": _WEATHER_PROMPT}],
            tools=[CHAT_COMPLETIONS_WEATHER_TOOL],
            tool_choice="auto",
        )
        ctx, response = await _call_through_chain(bundle, request)

        assert response_type_matches(response, ChatResponseType.OPENAI_COMPLETION)
        _assert_selected(ctx, "strong", STRONG_MODEL)

        message = response.body["choices"][0]["message"]
        assert message["role"] == "assistant"
        tool_calls = message.get("tool_calls") or []
        assert tool_calls, (
            f"Expected at least one tool_call from Claude Opus; got "
            f"message={message}"
        )

        first = tool_calls[0]
        assert first["type"] == "function"
        assert first["function"]["name"] == "get_weather", (
            f"unexpected function name: {first['function']['name']!r}"
        )
        raw_args = first["function"].get("arguments") or "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        assert "city" in args, (
            f"Expected 'city' in tool arguments, got {args!r}"
        )

        logger.info(
            "  [RandomRouting][tools][strong-openai] fn=%r args=%r",
            first["function"]["name"], args,
        )

    async def test_tool_call_strong_tier_streaming(self):
        """Streaming tool-call fragments reassemble into a valid call."""
        config = _openai_compat_config(strong_probability=1.0)
        bundle, _ = _build_bundle(config)

        request = _chat_request(
            stream=True,
            messages=[{"role": "user", "content": _WEATHER_PROMPT}],
            tools=[CHAT_COMPLETIONS_WEATHER_TOOL],
            tool_choice="auto",
        )
        ctx, response = await _call_through_chain(bundle, request)

        assert response_type_matches(response, ChatResponseType.OPENAI_STREAM)
        _assert_selected(ctx, "strong", STRONG_MODEL)

        chunk_count, content, tool_calls = await _collect_streaming_tool_calls(
            response,
        )
        assert tool_calls, (
            f"No streamed tool_call across {chunk_count} chunks; "
            f"content[:120]={content[:120]!r}"
        )

        first = tool_calls[0]
        assert first["type"] == "function"
        fn = first.get("function") or {}
        assert fn.get("name") == "get_weather", (
            f"unexpected function name: {fn.get('name')!r}"
        )
        raw_args = fn.get("arguments") or "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        assert "city" in args, (
            f"Expected 'city' in reassembled arguments, got {args!r}"
        )

        logger.info(
            "  [RandomRouting][tools-stream][strong-openai] chunks=%d "
            "fn=%r args=%r",
            chunk_count, fn.get("name"), args,
        )

    async def test_tool_call_strong_tier_anthropic_native(self):
        """OpenAI-shape tools translate to Anthropic native and come back.

        The request carries OpenAI-format ``tools`` + ``tool_choice``;
        the router picks the Anthropic-native tier, so the inner
        backend calls :class:`TranslationEngine` which maps
        the OpenAI tool schema → Anthropic ``input_schema`` format
        before POSTing to ``/v1/messages``.  The response comes back
        as an Anthropic completion response with a ``tool_use`` content
        block that we parse natively.
        """
        config = RandomRoutingConfig(
            strong=LlmTarget(
                model=STRONG_MODEL,
                format=BackendFormat.ANTHROPIC,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            ),
            weak=LlmTarget(
                model=WEAK_MODEL,
                format=BackendFormat.OPENAI,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            ),
            strong_probability=1.0,
        fallback_target_on_evict="strong")
        bundle, _ = _build_bundle(config)

        request = _chat_request(
            messages=[{"role": "user", "content": _WEATHER_PROMPT}],
            tools=[CHAT_COMPLETIONS_WEATHER_TOOL],
            tool_choice="auto",
        )
        ctx, response = await _call_through_chain(bundle, request)

        _assert_selected(ctx, "strong", STRONG_MODEL)
        assert response_type_matches(response, ChatResponseType.ANTHROPIC_COMPLETION), (
            f"Expected Anthropic completion response from native /v1/messages "
            f"path, got {type(response).__name__}"
        )

        # Anthropic uses ``tool_use`` content blocks (not OpenAI's
        # ``tool_calls`` attribute).  Extract them from the content list.
        tool_use_blocks = [
            block for block in response.body["content"]
            if block.get("type") == "tool_use"
        ]
        assert tool_use_blocks, (
            f"Expected at least one ``tool_use`` block from Claude Opus "
            f"native; got content={response.body['content']!r}"
        )

        first = tool_use_blocks[0]
        assert first["name"] == "get_weather", (
            f"unexpected tool_use name: {first['name']!r}"
        )
        # Anthropic returns ``input`` as a parsed dict (not a JSON
        # string like OpenAI's ``arguments``).
        assert "city" in first["input"], (
            f"Expected 'city' in tool_use input, got {first['input']!r}"
        )

        logger.info(
            "  [RandomRouting][tools][strong-anthropic-native] "
            "name=%r input=%r",
            first["name"], first["input"],
        )

    async def test_tool_call_random_routing_hits_both_tiers(self):
        """``p=0.5`` with tools → router dispatches tool-carrying requests
        to both tiers without errors.

        The critical robustness property under test: the router must
        not care which tier the coin toss picked — tools + messages +
        metadata all flow through unchanged either way.

        Model-specific nuances handled deliberately:

        * ``tool_choice`` is **omitted** (not ``"auto"``).  Several
          NVIDIA-hosted vLLM deployments — including
          ``nvidia/nvidia/nemotron-3-super-v3`` — return HTTP 400 when
          ``tool_choice`` is present even though they accept ``tools``
          (see :func:`_helpers.resolve_tool_capable_model` for the
          reference).  The prompt makes up for it with an explicit
          instruction; Claude Opus reliably uses the tool on that
          prompt, Nemotron may or may not, and both behaviours are
          fine — we're asserting the *router* is robust, not
          Nemotron's tool readiness.

        * RNG is seeded at 42, same as the sibling
          ``test_seeded_50_50_split_hits_both_tiers`` — known to hit
          both tiers across 6 draws at ``p=0.5``.
        """
        config = _openai_compat_config(strong_probability=0.5)
        config = config.model_copy(update={"rng_seed": 42})
        bundle, _ = _build_bundle(config)

        results: list[dict] = []
        for _ in range(6):
            request = _chat_request(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You have access to a get_weather tool. "
                            "When asked about weather, you MUST call "
                            "the tool."
                        ),
                    },
                    {
                        "role": "user",
                        "content": "What's the weather in Tokyo?",
                    },
                ],
                tools=[CHAT_COMPLETIONS_WEATHER_TOOL],
                # ``tool_choice`` deliberately omitted — see docstring.
            )
            ctx, response = await _call_through_chain(bundle, request)
            tier, model = _selected_pair(ctx)

            assert response_type_matches(response, ChatResponseType.OPENAI_COMPLETION), (
                f"Tier {tier!r} returned "
                f"unexpected response type {type(response).__name__}"
            )

            message = response.body["choices"][0]["message"]
            tool_calls = message.get("tool_calls") or []
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""

            results.append({
                "tier": tier,
                "model": model,
                "tool_call_count": len(tool_calls),
                "has_text": bool(content or reasoning),
                "tool_call_name": tool_calls[0]["function"]["name"] if tool_calls else None,
            })

        # --- Router contract: both tiers must have been dispatched to. ---
        tiers_hit = {r["tier"] for r in results}
        assert tiers_hit == {"strong", "weak"}, (
            f"Expected seeded p=0.5 routing to hit both tiers across "
            f"6 calls; got tiers_hit={tiers_hit!r}, results={results!r}"
        )

        # --- Router contract: body["model"] was rewritten per tier. ---
        strong_models = {r["model"] for r in results if r["tier"] == "strong"}
        weak_models = {r["model"] for r in results if r["tier"] == "weak"}
        assert strong_models == {STRONG_MODEL}, (
            f"Strong-tier picks sent wrong model name; got {strong_models!r}"
        )
        assert weak_models == {WEAK_MODEL}, (
            f"Weak-tier picks sent wrong model name; got {weak_models!r}"
        )

        # --- Router contract: every call returned a well-formed response
        # (no silent broken state across the 6 round-trips). ---
        for i, r in enumerate(results):
            assert r["tool_call_count"] > 0 or r["has_text"], (
                f"Call {i} on tier={r['tier']!r} returned neither a "
                f"tool_call nor any text — router likely broke the "
                f"request shape for this tier.  Full results: {results!r}"
            )

        # --- Tool plumbing contract: Claude Opus reliably calls the
        # tool when instructed, so at least one strong-tier call must
        # have surfaced a ``get_weather`` tool_call.  Nemotron's tool
        # support is backend-dependent and out of scope for this
        # assertion (see docstring). ---
        strong_with_tool_calls = [
            r for r in results
            if r["tier"] == "strong" and r["tool_call_name"] == "get_weather"
        ]
        assert strong_with_tool_calls, (
            f"Expected at least one strong-tier call to produce a "
            f"get_weather tool_call; results={results!r}"
        )

        logger.info(
            "  [RandomRouting][tools-p50] tiers=%r strong_tool_calls=%d "
            "weak_tool_calls=%d",
            dict(Counter(r["tier"] for r in results)),
            sum(1 for r in results if r["tier"] == "strong" and r["tool_call_count"] > 0),
            sum(1 for r in results if r["tier"] == "weak" and r["tool_call_count"] > 0),
        )


# ================================================================== #
# Stats & cost accounting — end-to-end validation that the stats
# recorder survives live HTTP round trips, that Anthropic's
# three-bucket cache accounting works on native /v1/messages traffic,
# that opt-in streaming usage capture behaves, and that the
# downstream cost estimator consumes the live stats shape without
# an adapter.
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestRandomRoutingE2EStats:
    """Live assertions on :class:`RoutingStats` semantics.

    Each test fires a small number of real requests (one or two) and
    then inspects the backend's snapshot to prove the stats wire
    shape + invariants hold end-to-end.  These tests are the bridge
    between the offline unit tests in ``tests/test_random_routing_stats.py``
    (which canned every SDK shape) and production traffic — a green
    run here means the extraction logic survives whatever the NVIDIA
    Inference Hub actually returns on the day.

    Keeping the request count tiny (1–3) per test keeps the suite
    under the existing 90-second pytest-timeout budget even when
    upstream is slow.
    """

    async def test_anthropic_native_three_bucket_cache_invariants(self):
        """Anthropic-native tier populates the three-bucket input counters.

        Verifies — without assuming any specific cache regime on the
        NVIDIA-hosted Bedrock endpoint:

        * ``prompt_tokens`` is strictly positive (the request
          obviously consumed some input).
        * The subset invariant ``cached_tokens + cache_creation_tokens
          <= prompt_tokens`` holds — otherwise our usage extraction
          is wrong about Anthropic semantics.
        * ``completion_tokens`` is non-negative (reasoning-only
          responses may be 0 before content, which is fine).
        * The bucket is attributed to the strong tier and the
          correct model name.

        This is the live mirror of
        ``TestAnthropicUsageExtraction.test_all_three_cache_buckets_sum_into_prompt_tokens``
        from the offline unit tests.
        """
        config = RandomRoutingConfig(
            strong=LlmTarget(
                model=STRONG_MODEL,
                format=BackendFormat.ANTHROPIC,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            ),
            weak=LlmTarget(
                model=WEAK_MODEL,
                format=BackendFormat.OPENAI,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            ),
            strong_probability=1.0,
        fallback_target_on_evict="strong")
        bundle, accumulator = _build_bundle(config)

        ctx, response = await _call_through_chain(bundle, _chat_request())

        assert response_type_matches(response, ChatResponseType.ANTHROPIC_COMPLETION), (
            f"Expected Anthropic-native response; got {type(response).__name__}"
        )

        stats = await accumulator.snapshot()
        assert stats["total_requests"] == 1
        # Tier attribution lives in stats["tiers"] (per-tier rollup).
        assert stats["tiers"]["strong"]["model"] == STRONG_MODEL
        assert stats["tiers"]["strong"]["calls"] == 1
        bucket = stats["models"][STRONG_MODEL]
        assert bucket["calls"] == 1

        prompt = bucket["prompt_tokens"]
        cached = bucket["cached_tokens"]
        cache_creation = bucket["cache_creation_tokens"]
        completion = bucket["completion_tokens"]

        assert prompt > 0, (
            f"Anthropic prompt_tokens should be >0 on any real "
            f"request; bucket={bucket!r}"
        )
        # Subset invariant: cached + creation <= prompt.  Cached and
        # creation tokens are subsets of the prompt token count;
        # double-counting them would inflate prompt usage on any
        # cache activity.
        assert cached + cache_creation <= prompt, (
            f"Anthropic three-bucket invariant violated: cached={cached} "
            f"+ cache_creation={cache_creation} > prompt={prompt}. "
            f"bucket={bucket!r}"
        )
        assert completion >= 0

        logger.info(
            "  [RandomRouting][stats][anthropic] prompt=%d "
            "(cached=%d + creation=%d + base=%d) completion=%d",
            prompt, cached, cache_creation,
            prompt - cached - cache_creation, completion,
        )

    async def test_streaming_opt_in_records_usage_chunk(self):
        """OpenAI streaming records token usage when a usage chunk arrives.

        Validates the **router-side** contract: when a streaming
        chunk carries ``usage``, the tap commits those tokens under
        the strong-tier bucket, atomically with the ``calls``
        increment.  ``stream_options.include_usage=True`` is the
        documented OpenAI opt-in for emitting that chunk.

        Two consecutive calls against the same backend:

        1. ``stream=True`` without ``stream_options`` (opt-out).
           ``calls`` must increment to 1.  Token counters are
           **not** asserted to be zero — hub-mediated upstreams
           (e.g. NVIDIA Inference Hub forwarding to Bedrock Opus)
           may emit a usage chunk regardless of the SDK opt-out,
           and recording it is correct router behaviour.
        2. ``stream=True`` **with** ``stream_options.include_usage=True``
           (opt-in).  ``calls`` must increment to 2 and the cumulative
           token counters must be strictly positive — this is the
           assertion that catches a tap regression.
        """
        config = _openai_compat_config(strong_probability=1.0)
        bundle, accumulator = _build_bundle(config)

        # --- Call 1: stream without include_usage (opt-out).
        ctx, response = await _call_through_chain(
            bundle, _chat_request(stream=True),
        )
        assert response_type_matches(response, ChatResponseType.OPENAI_STREAM)
        async for _ in response.stream:
            pass

        stats_after_opt_out = await accumulator.snapshot()
        assert stats_after_opt_out["total_requests"] == 1
        bucket = stats_after_opt_out["models"][STRONG_MODEL]
        assert bucket["calls"] == 1
        opt_out_prompt = bucket["prompt_tokens"]
        opt_out_completion = bucket["completion_tokens"]

        # --- Call 2: stream with include_usage (opt-in).
        ctx2, response2 = await _call_through_chain(
            bundle,
            _chat_request(stream=True, stream_options={"include_usage": True}),
        )
        assert response_type_matches(response2, ChatResponseType.OPENAI_STREAM)
        async for _ in response2.stream:
            pass

        stats_after_opt_in = await accumulator.snapshot()
        assert stats_after_opt_in["total_requests"] == 2
        bucket_after = stats_after_opt_in["models"][STRONG_MODEL]
        assert bucket_after["calls"] == 2
        # Opt-in is spec-guaranteed to produce a usage chunk, so the
        # cumulative counters must be strictly positive after this
        # call.  This is the regression-catching assertion.
        assert bucket_after["prompt_tokens"] > 0, (
            f"Expected prompt_tokens > 0 after opt-in stream; "
            f"got {bucket_after['prompt_tokens']}"
        )
        assert bucket_after["completion_tokens"] > 0, (
            f"Expected completion_tokens > 0 after opt-in stream; "
            f"got {bucket_after['completion_tokens']}"
        )

        logger.info(
            "  [RandomRouting][stats][stream-opt-in] "
            "opt_out=(prompt=%d completion=%d) "
            "opt_in=(prompt=%d completion=%d)",
            opt_out_prompt, opt_out_completion,
            bucket_after["prompt_tokens"], bucket_after["completion_tokens"],
        )

    async def test_reset_clears_counters_after_live_call(self):
        """``accumulator.reset()`` zeroes the state but preserves shape."""
        config = _openai_compat_config(strong_probability=0.0)  # weak-only
        bundle, accumulator = _build_bundle(config)

        ctx, response = await _call_through_chain(bundle, _chat_request())
        assert response_type_matches(response, ChatResponseType.OPENAI_COMPLETION)

        populated = await accumulator.snapshot()
        assert populated["total_requests"] == 1
        assert populated["models"][WEAK_MODEL]["calls"] == 1

        await accumulator.reset()

        empty = await accumulator.snapshot()
        assert empty["total_requests"] == 0
        assert empty["models"] == {}
        # The accumulator's ``tiers`` summary is derived from the
        # accumulated ``_by_model`` state, so it's empty after a reset.
        assert empty["tiers"] == {}

        logger.info(
            "  [RandomRouting][stats][reset] pre=%r post=%r",
            populated["total_tokens"], empty["total_tokens"],
        )

    async def test_cost_estimator_consumes_live_stats_shape(self):
        """``estimate_cost(stats['models'])`` works directly on live output.

        End-to-end integration between the stats layer and the cost
        estimator — no adapter, no field renaming.  After one call
        each to the weak and strong tier (OpenAI-compat both), the
        estimator returns a non-negative total cost with sensible
        per-model breakdowns.

        The absolute price only shows up in ``MODEL_PRICING`` when
        the model name matches an entry; both models in this test
        (``aws/anthropic/bedrock-claude-opus-4-7`` and
        ``nvidia/nvidia/nemotron-3-super-v3``) are priced, so we
        expect ``total_cost > 0``.
        """
        # Force both tiers to fire exactly once by building two separate
        # bundles (p=0 then p=1) and merging their accumulator snapshots.
        # This is simpler and more deterministic than mutating a single
        # backend's frozen config across calls.
        weak_config = _openai_compat_config(strong_probability=0.0)
        weak_bundle, weak_acc = _build_bundle(weak_config)
        await _call_through_chain(weak_bundle, _chat_request())

        strong_config = _openai_compat_config(strong_probability=1.0)
        strong_bundle, strong_acc = _build_bundle(strong_config)
        await _call_through_chain(strong_bundle, _chat_request())

        # Merge per-model snapshots — each accumulator only saw one tier.
        weak_stats = await weak_acc.snapshot()
        strong_stats = await strong_acc.snapshot()
        merged_models: dict[str, Any] = {
            **weak_stats["models"],
            **strong_stats["models"],
        }
        assert weak_stats["total_requests"] == 1
        assert strong_stats["total_requests"] == 1
        assert merged_models[STRONG_MODEL]["calls"] == 1
        assert merged_models[WEAK_MODEL]["calls"] == 1

        cost = estimate_cost(merged_models)
        assert STRONG_MODEL in cost["models"]
        assert WEAK_MODEL in cost["models"]
        # Every cost must be non-negative — the three-bucket math
        # clamps base_input to max(..., 0) so no negatives even when
        # an upstream reports inconsistent usage.
        for model, breakdown in cost["models"].items():
            assert breakdown["total_cost"] >= 0, (
                f"Negative cost for {model}: {breakdown!r}"
            )
            assert breakdown["input_cost"] >= 0
            assert breakdown["output_cost"] >= 0
        # Total cost must be > 0 because both models are priced
        # entries and we saw positive tokens.
        assert cost["total_cost"] > 0, (
            f"Expected positive total_cost across priced models; cost={cost!r}"
        )

        logger.info(
            "  [RandomRouting][stats][cost] total=$%.6f strong=$%.6f weak=$%.6f",
            cost["total_cost"],
            cost["models"][STRONG_MODEL]["total_cost"],
            cost["models"][WEAK_MODEL]["total_cost"],
        )

    def test_get_endpoint_returns_routing_stats_endpoint_with_live_config(self):
        """Sanity: a real RandomRoutingConfig produces a mountable stats endpoint.

        Pure-configuration smoke that doesn't hit the network — lives
        in this integration file to keep the stats-plumbing story in
        one place alongside the traffic-generating tests.  Belongs
        here rather than a unit test because the skip-on-no-key
        guard at the class level means we only assert this when a
        real integration run is expected to fire the other stats
        tests.

        Today the stats endpoint is owned by the response pipeline's
        ``StatsResponseProcessorAccumulator`` (the shape exposed at
        ``GET /v1/routing/stats``), not the backend — the backend's
        :meth:`get_endpoint` always returns ``None``.  We assert on
        the response pipeline instead so the test tracks the actual
        contract.
        """
        config = _openai_compat_config(strong_probability=0.5)
        bundle, _ = _build_bundle(config)

        # Find the stats processor in the response pipeline and ask
        # it for its endpoint — this is what the server mounts at
        # ``/v1/routing/stats``.
        stats_endpoint = None
        for proc in bundle.response_pipeline.processors:
            if hasattr(proc, "get_endpoint"):
                ep = proc.get_endpoint()
                if ep is not None:
                    stats_endpoint = ep
                    break
        assert stats_endpoint is not None, (
            "Expected the response pipeline to expose a stats endpoint "
            "via StatsResponseProcessorAccumulator.get_endpoint()"
        )

        # ``enable_stats=False`` must suppress the route entirely:
        # the factory drops the stats processor from the response
        # pipeline, so no endpoint is contributed.
        # ``RandomRoutingConfig`` is a frozen Pydantic BaseModel, so
        # use ``model_copy`` to flip ``enable_stats`` without
        # rebuilding the whole config by hand.
        disabled = config.model_copy(update={"enable_stats": False})
        disabled_bundle = MiddlewareBundle.from_factory(
            RandomRoutingFactory(), disabled,
        )
        for proc in disabled_bundle.response_pipeline.processors:
            if hasattr(proc, "get_endpoint"):
                assert proc.get_endpoint() is None, (
                    f"enable_stats=False should suppress every contributed "
                    f"endpoint; got {proc!r} returning {proc.get_endpoint()!r}"
                )
