# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Unit tests for :class:`RandomRoutingLLMBackend` (V2 usage case)."""

from __future__ import annotations

import random
from typing import Any, cast
from unittest.mock import ANY, patch

import pytest

from switchyard.lib.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from switchyard.lib.backends.multi_llm_backend import MultiLLMBackend
from switchyard.lib.backends.openai_llm_backend import OpenAILLMBackend
from switchyard.lib.chat_request import (
    ChatRequestType,
    OpenAIChatRequest,
)
from switchyard.lib.chat_request.base import ChatRequest
from switchyard.lib.chat_response.base import (
    ChatResponse,
    ChatResponseType,
)
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    BackendTier,
    RandomRoutingConfig,
    RandomRoutingLLMBackend,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import LLMBackend

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


class _StubResponse(ChatResponse):
    """Minimal concrete ChatResponse for backend return values."""

    def __init__(self, label: str) -> None:
        self.label = label

    @property
    def response_type(self) -> ChatResponseType:
        return ChatResponseType.COMPLETION


def _make_request(**body_overrides: Any) -> OpenAIChatRequest:
    body: dict[str, Any] = {
        "model": "client-sent-model",
        "messages": [{"role": "user", "content": "hi"}],
    }
    body.update(body_overrides)
    return OpenAIChatRequest(body)  # type: ignore[arg-type]


def _make_router(
    *,
    strong_model: str = "strong-m",
    weak_model: str = "weak-m",
    strong_probability: float = 0.5,
    seed: int | None = 42,
    strong_format: BackendFormat = BackendFormat.OPENAI,
    weak_format: BackendFormat = BackendFormat.OPENAI,
    strong_backend: LLMBackend | None = None,
    weak_backend: LLMBackend | None = None,
) -> RandomRoutingLLMBackend:
    """Build a router with tier-builder hooks patched so tests don't
    construct real OpenAI/Anthropic clients."""
    config = RandomRoutingConfig(
        strong=BackendTier(
            model=strong_model,
            backend_format=strong_format,
            api_key="test-strong-key",
            base_url="https://example.invalid/v1",
        ),
        weak=BackendTier(
            model=weak_model,
            backend_format=weak_format,
            api_key="test-weak-key",
            base_url="https://example.invalid/v1",
        ),
        strong_probability=strong_probability,
    )
    rng = random.Random(seed) if seed is not None else None

    # Pre-build stub inner backends; the build helper returns them in
    # order of call.
    stub_strong = strong_backend if strong_backend is not None else _RecordingBackend(tag="strong")
    stub_weak = weak_backend if weak_backend is not None else _RecordingBackend(tag="weak")

    with patch.object(
        RandomRoutingLLMBackend, "_build_backend",
        side_effect=[stub_strong, stub_weak],
    ):
        return RandomRoutingLLMBackend(config, rng=rng)


class _RecordingBackend(LLMBackend):
    """Async backend that records every call and returns a tagged response."""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.calls: list[dict[str, Any]] = []

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def call(
        self, ctx: ProxyContext, request: Any,
    ) -> ChatResponse:
        self.calls.append({
            "body_snapshot": dict(request.body),
            "request": request,
            "ctx": ctx,
        })
        return _StubResponse(self.tag)


# ---------------------------------------------------------------------------
# supported_request_types
# ---------------------------------------------------------------------------


class TestSupportedRequestTypes:
    def test_returns_all_chat_request_types(self):
        router = _make_router()
        assert set(router.supported_request_types) == set(ChatRequestType)


# ---------------------------------------------------------------------------
# Inner backend construction (real ``_build_backend`` path, clients mocked)
# ---------------------------------------------------------------------------


class TestBuildBackend:
    def test_build_tiers_lives_on_multi_backend_base(self):
        class _ReusableBuilderBackend(MultiLLMBackend):
            @classmethod
            def _build_backend(cls, tier: BackendTier) -> LLMBackend:
                return _RecordingBackend(tag=tier.model)

            def _pick_tier(
                self, ctx: ProxyContext, request: ChatRequest,  # noqa: ARG002
            ) -> str:
                return "primary"

        tier = BackendTier(
            model="shared-builder-model",
            backend_format=BackendFormat.OPENAI,
        )

        single_backend = _ReusableBuilderBackend.build_backend(tier)
        built = _ReusableBuilderBackend.build_tiers({"primary": tier})

        backend, model = built["primary"]
        assert isinstance(single_backend, _RecordingBackend)
        assert single_backend.tag == "shared-builder-model"
        assert isinstance(backend, _RecordingBackend)
        assert backend.tag == "shared-builder-model"
        assert model == "shared-builder-model"

    def test_openai_format_builds_openai_backend(self):
        tier = BackendTier(
            model="gpt-5.2",
            backend_format=BackendFormat.OPENAI,
            api_key="sk-openai",
            base_url="https://openai.test/v1",
            timeout=15.0,
        )
        with patch(
            "switchyard.lib.llm_client.OpenAILLMClient"
        ) as mock_client_cls:
            mock_client_cls.return_value = "mock-openai-client"
            backend = RandomRoutingLLMBackend._build_backend(tier)

        assert isinstance(backend, OpenAILLMBackend)
        mock_client_cls.assert_called_once_with(
            api_key="sk-openai",
            base_url="https://openai.test/v1",
            timeout=15.0,
        )

    def test_anthropic_format_builds_anthropic_backend(self):
        tier = BackendTier(
            model="claude-opus-4-6",
            backend_format=BackendFormat.ANTHROPIC,
            api_key="sk-ant",
            base_url="https://api.anthropic.com/v1",  # note trailing /v1
            timeout=30.0,
        )
        # Mock both the SDK client constructor and the V2 backend
        # constructor at their source modules — ``_build_backend`` uses
        # local ``from X import Y``, so patches need to intercept the
        # name in X's namespace.  Asserting just ``_build_backend``'s
        # wiring, not ``AnthropicNativeLLMBackend.__init__``'s SDK
        # introspection.
        with patch("anthropic.AsyncAnthropic") as mock_async_anth, patch(
            "switchyard.lib.backends.anthropic_native_llm_backend"
            ".AnthropicNativeLLMBackend"
        ) as mock_backend_cls:
            mock_async_anth.return_value = "mock-anthropic-client"
            mock_backend_cls.return_value = "mock-backend-instance"
            result = RandomRoutingLLMBackend._build_backend(tier)

        # ``/v1`` must be stripped for Anthropic — the SDK appends it itself.
        mock_async_anth.assert_called_once_with(
            api_key="sk-ant",
            base_url="https://api.anthropic.com",
            timeout=30.0,
            default_headers=ANY,
        )
        # Tier's (default-empty) tuning propagates to the backend ctor.
        mock_backend_cls.assert_called_once_with(
            "mock-anthropic-client", tuning=tier.tuning,
        )
        assert result == "mock-backend-instance"

    def test_anthropic_without_base_url_omits_base_url_kwarg(self):
        tier = BackendTier(
            model="claude-opus-4-6",
            backend_format=BackendFormat.ANTHROPIC,
            api_key="sk-ant",
            # no base_url → SDK default
        )
        with patch("anthropic.AsyncAnthropic") as mock_async_anth, patch(
            "switchyard.lib.backends.anthropic_native_llm_backend"
            ".AnthropicNativeLLMBackend"
        ):
            RandomRoutingLLMBackend._build_backend(tier)

        # Only ``api_key`` should have been passed — ``base_url`` /
        # ``timeout`` must NOT appear as kwargs.
        mock_async_anth.assert_called_once_with(api_key="sk-ant", default_headers=ANY)

    def test_anthropic_without_timeout_omits_timeout_kwarg(self):
        tier = BackendTier(
            model="claude-opus-4-6",
            backend_format=BackendFormat.ANTHROPIC,
            api_key="sk-ant",
            base_url="https://api.anthropic.com",
        )
        with patch("anthropic.AsyncAnthropic") as mock_async_anth, patch(
            "switchyard.lib.backends.anthropic_native_llm_backend"
            ".AnthropicNativeLLMBackend"
        ):
            RandomRoutingLLMBackend._build_backend(tier)

        mock_async_anth.assert_called_once_with(
            api_key="sk-ant",
            base_url="https://api.anthropic.com",
            default_headers=ANY,
        )

    def test_auto_format_uses_openai_when_messages_probe_fails(self):
        tier = BackendTier(
            model="anthropic/claude-chat-only",
            backend_format=BackendFormat.AUTO,
            api_key="sk-test",
            base_url="https://provider.test/v1",
        )
        with patch(
            "switchyard.lib.llm_client.OpenAILLMClient"
        ) as mock_client_cls, patch(
            "switchyard.lib.backends.backend_format_resolver."
            "probe_anthropic_messages_support_sync",
            return_value=False,
        ) as mock_probe:
            mock_client_cls.return_value = "mock-openai-client"
            backend = RandomRoutingLLMBackend._build_backend(tier)

        assert isinstance(backend, OpenAILLMBackend)
        mock_probe.assert_called_once_with(
            base_url="https://provider.test/v1",
            api_key="sk-test",
        )

    def test_auto_format_uses_openai_for_non_anthropic_model_without_probe(self):
        tier = BackendTier(
            model="openai/gpt-5.2",
            backend_format=BackendFormat.AUTO,
            api_key="sk-test",
            base_url="https://provider.test/v1",
        )
        with patch(
            "switchyard.lib.llm_client.OpenAILLMClient"
        ) as mock_client_cls, patch(
            "switchyard.lib.backends.backend_format_resolver."
            "probe_anthropic_messages_support_sync",
            side_effect=AssertionError("should not probe non-Anthropic model"),
        ):
            mock_client_cls.return_value = "mock-openai-client"
            backend = RandomRoutingLLMBackend._build_backend(tier)

        assert isinstance(backend, OpenAILLMBackend)
        mock_client_cls.assert_called_once_with(
            api_key="sk-test",
            base_url="https://provider.test/v1",
            timeout=None,
        )

    def test_auto_format_uses_anthropic_when_messages_probe_succeeds(self):
        tier = BackendTier(
            model="anthropic/claude-maybe-native",
            backend_format=BackendFormat.AUTO,
            api_key="sk-test",
            base_url="https://provider.test/v1",
        )
        with patch(
            "switchyard.lib.llm_client.OpenAILLMClient"
        ) as mock_client_cls, patch(
            "switchyard.lib.backends.backend_format_resolver."
            "probe_anthropic_messages_support_sync",
            return_value=True,
        ) as mock_probe, patch("anthropic.AsyncAnthropic") as mock_async_anth, patch(
            "switchyard.lib.backends.anthropic_native_llm_backend."
            "AnthropicNativeLLMBackend",
        ) as mock_native_backend_cls:
            mock_client_cls.return_value = "mock-openai-client"
            mock_async_anth.return_value = "mock-anthropic-client"
            mock_native_backend_cls.return_value = "mock-native-backend"
            backend = RandomRoutingLLMBackend._build_backend(tier)

        assert backend == "mock-native-backend"
        mock_client_cls.assert_not_called()
        mock_probe.assert_called_once_with(
            base_url="https://provider.test/v1",
            api_key="sk-test",
        )

    def test_auto_format_can_use_native_only_for_anthropic_only_tuning(self):
        tier = BackendTier(
            model="anthropic/claude-maybe-native",
            backend_format=BackendFormat.AUTO,
            api_key="sk-test",
            base_url="https://provider.test/v1",
            tuning=LLMBackendTuning(reasoning_effort=ReasoningEffort.XHIGH),
        )
        with patch(
            "switchyard.lib.backends.backend_format_resolver."
            "probe_anthropic_messages_support_sync",
            return_value=True,
        ), patch("anthropic.AsyncAnthropic") as mock_async_anth, patch(
            "switchyard.lib.backends.anthropic_native_llm_backend."
            "AnthropicNativeLLMBackend",
        ) as mock_native_backend_cls:
            mock_async_anth.return_value = "mock-anthropic-client"
            mock_native_backend_cls.return_value = "mock-native-backend"
            backend = RandomRoutingLLMBackend._build_backend(tier)

        assert backend == "mock-native-backend"

    @pytest.mark.parametrize(
        ("tier", "match"),
        [
            (
                BackendTier(
                    model="maybe-native",
                    backend_format=BackendFormat.AUTO,
                    api_key="sk-test",
                ),
                "requires base_url",
            ),
            (
                BackendTier(
                    model="maybe-native",
                    backend_format=BackendFormat.AUTO,
                    base_url="https://provider.test/v1",
                ),
                "requires api_key",
            ),
        ],
    )
    def test_auto_format_requires_probe_inputs(
        self, tier: BackendTier, match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            RandomRoutingLLMBackend._build_backend(tier)


# ---------------------------------------------------------------------------
# Tier tuning propagation
# ---------------------------------------------------------------------------


class TestTuningPropagation:
    """The tier's ``LLMBackendTuning`` must flow through ``_build_backend``
    into the inner backend's constructor.  Random routing itself doesn't
    apply the tuning — each inner backend does — but we assert the
    wiring here so the contract stays verifiable."""

    def test_openai_receives_tier_tuning(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        tuning = LLMBackendTuning(
            max_output_tokens=16000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        tier = BackendTier(
            model="gpt-5.2",
            backend_format=BackendFormat.OPENAI,
            api_key="sk-openai",
            base_url="https://openai.test/v1",
            tuning=tuning,
        )
        with patch(
            "switchyard.lib.llm_client.OpenAILLMClient"
        ) as mock_client_cls, patch(
            "switchyard.lib.backends.openai_llm_backend.OpenAILLMBackend"
        ) as mock_backend_cls:
            mock_client_cls.return_value = "mock-openai-client"
            RandomRoutingLLMBackend._build_backend(tier)

        mock_backend_cls.assert_called_once_with(
            "mock-openai-client", tuning=tuning,
        )

    def test_anthropic_receives_tier_tuning(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        tuning = LLMBackendTuning(
            max_output_tokens=32000,
            reasoning_effort=ReasoningEffort.MEDIUM,
        )
        tier = BackendTier(
            model="claude-opus-4-6",
            backend_format=BackendFormat.ANTHROPIC,
            api_key="sk-ant",
            base_url="https://api.anthropic.com/v1",
            tuning=tuning,
        )
        with patch("anthropic.AsyncAnthropic") as mock_async_anth, patch(
            "switchyard.lib.backends.anthropic_native_llm_backend"
            ".AnthropicNativeLLMBackend"
        ) as mock_backend_cls:
            mock_async_anth.return_value = "mock-anthropic-client"
            RandomRoutingLLMBackend._build_backend(tier)

        mock_backend_cls.assert_called_once_with(
            "mock-anthropic-client", tuning=tuning,
        )


# ---------------------------------------------------------------------------
# Distribution sanity (deterministic, stubbed inner backends)
# ---------------------------------------------------------------------------


class TestDistribution:
    @pytest.mark.parametrize("p", [0.25, 0.5, 0.75])
    async def test_long_run_matches_strong_probability(self, p: float):
        strong = _RecordingBackend(tag="strong")
        weak = _RecordingBackend(tag="weak")
        router = _make_router(
            strong_probability=p, seed=1234,
            strong_backend=strong, weak_backend=weak,
        )
        trials = 10_000
        for _ in range(trials):
            await router.call(ProxyContext(), _make_request())

        strong_frac = len(strong.calls) / trials
        # 10k trials, Bernoulli std ≈ 0.005 for p=0.5, ~±1.5% at 3σ.
        assert abs(strong_frac - p) < 0.02, (
            f"strong_frac={strong_frac:.3f} expected ≈ {p:.3f}"
        )
        assert len(strong.calls) + len(weak.calls) == trials

    async def test_probability_zero_always_weak(self):
        strong = _RecordingBackend(tag="strong")
        weak = _RecordingBackend(tag="weak")
        router = _make_router(
            strong_probability=0.0, seed=7,
            strong_backend=strong, weak_backend=weak,
        )
        for _ in range(1_000):
            await router.call(ProxyContext(), _make_request())
        assert strong.calls == []
        assert len(weak.calls) == 1_000

    async def test_probability_one_always_strong(self):
        strong = _RecordingBackend(tag="strong")
        weak = _RecordingBackend(tag="weak")
        router = _make_router(
            strong_probability=1.0, seed=7,
            strong_backend=strong, weak_backend=weak,
        )
        for _ in range(1_000):
            await router.call(ProxyContext(), _make_request())
        assert len(strong.calls) == 1_000
        assert weak.calls == []

    async def test_default_rng_is_per_instance(self):
        # Two routers with no seed must get independent RNG state.
        router_a = _make_router(seed=None)
        router_b = _make_router(seed=None)
        for _ in range(200):
            await router_a.call(ProxyContext(), _make_request())
            await router_b.call(ProxyContext(), _make_request())


# ---------------------------------------------------------------------------
# Model rewrite + metadata
# ---------------------------------------------------------------------------


class TestModelRewrite:
    async def test_strong_tier_rewrites_model(self):
        strong = _RecordingBackend(tag="strong")
        router = _make_router(
            strong_probability=1.0, seed=7,
            strong_model="sonnet-4-5", weak_model="haiku-3-5",
            strong_backend=strong,
        )
        request = _make_request(model="client-sent")
        await router.call(ProxyContext(), request)

        assert request.body["model"] == "sonnet-4-5"
        assert strong.calls[0]["body_snapshot"]["model"] == "sonnet-4-5"

    async def test_weak_tier_rewrites_model(self):
        weak = _RecordingBackend(tag="weak")
        router = _make_router(
            strong_probability=0.0, seed=7,
            strong_model="sonnet-4-5", weak_model="haiku-3-5",
            weak_backend=weak,
        )
        request = _make_request(model="client-sent")
        await router.call(ProxyContext(), request)

        assert request.body["model"] == "haiku-3-5"
        assert weak.calls[0]["body_snapshot"]["model"] == "haiku-3-5"

    async def test_other_body_fields_untouched(self):
        weak = _RecordingBackend(tag="weak")
        router = _make_router(
            strong_probability=0.0, seed=7, weak_backend=weak,
        )
        request = _make_request(
            messages=[{"role": "user", "content": "keep me"}],
            temperature=0.3,
            max_tokens=1234,
        )
        await router.call(ProxyContext(), request)

        snapshot = weak.calls[0]["body_snapshot"]
        assert snapshot["messages"] == [
            {"role": "user", "content": "keep me"},
        ]
        assert snapshot["temperature"] == 0.3
        assert snapshot["max_tokens"] == 1234


class TestMetadata:
    async def test_strong_positional_label_written_to_ctx(self):
        router = _make_router(strong_probability=1.0, seed=7)
        ctx = ProxyContext()
        await router.call(ctx, _make_request())
        assert ctx.metadata["_random_routing_tier"] == "strong"
        assert ctx.metadata["_proxy_actual_model"] == "strong-m"

    async def test_weak_positional_label_written_to_ctx(self):
        router = _make_router(strong_probability=0.0, seed=7)
        ctx = ProxyContext()
        await router.call(ctx, _make_request())
        assert ctx.metadata["_random_routing_tier"] == "weak"
        assert ctx.metadata["_proxy_actual_model"] == "weak-m"


# ---------------------------------------------------------------------------
# Delegation integrity
# ---------------------------------------------------------------------------


class TestDelegation:
    async def test_inner_backend_response_flows_back(self):
        router = _make_router(strong_probability=1.0, seed=7)
        result = await router.call(ProxyContext(), _make_request())
        assert isinstance(result, _StubResponse)
        assert result.label == "strong"

    async def test_exactly_one_backend_sees_each_request(self):
        strong = _RecordingBackend(tag="strong")
        weak = _RecordingBackend(tag="weak")
        router = _make_router(
            strong_probability=0.5, seed=42,
            strong_backend=strong, weak_backend=weak,
        )
        for _ in range(50):
            await router.call(ProxyContext(), _make_request())
        assert len(strong.calls) + len(weak.calls) == 50


# ---------------------------------------------------------------------------
# Heterogeneous tiers (OpenAI + Anthropic)
# ---------------------------------------------------------------------------


class TestHeterogeneousTiers:
    async def test_strong_anthropic_weak_openai(self):
        """Smoke test: strong tier speaks Anthropic, weak speaks OpenAI.

        Each tier's stub records the call; we just need the router to
        dispatch without caring about the inner wire format.
        """
        strong = _RecordingBackend(tag="strong-anthropic")
        weak = _RecordingBackend(tag="weak-openai")

        config = RandomRoutingConfig(
            strong=BackendTier(
                model="claude-opus-4-6",
                backend_format=BackendFormat.ANTHROPIC,
                api_key="ant-k",
                base_url="https://api.anthropic.com",
            ),
            weak=BackendTier(
                model="gpt-4o-mini",
                backend_format=BackendFormat.OPENAI,
                api_key="openai-k",
                base_url="https://api.openai.com/v1",
            ),
            strong_probability=0.5,
        )
        with patch.object(
            RandomRoutingLLMBackend, "_build_backend",
            side_effect=[strong, weak],
        ):
            router = RandomRoutingLLMBackend(config, rng=random.Random(42))

        for _ in range(100):
            await router.call(ProxyContext(), _make_request())

        assert len(strong.calls) + len(weak.calls) == 100
        assert len(strong.calls) > 0
        assert len(weak.calls) > 0
        # Each tier sees its own model name.
        assert all(
            c["body_snapshot"]["model"] == "claude-opus-4-6"
            for c in strong.calls
        )
        assert all(
            c["body_snapshot"]["model"] == "gpt-4o-mini"
            for c in weak.calls
        )


# ---------------------------------------------------------------------------
# _server_config in get_routing_stats()
# ---------------------------------------------------------------------------


class TestServerConfigInStats:
    """``get_routing_stats()`` surfaces the immutable launch config.

    Regression guard for the TB2 postmortem that motivated the
    feature: a run that silently used the wrong ``backend_format``
    on an Anthropic-only model had no visible signal in saved
    ``stats.json``.  ``_server_config.{strong,weak}.backend_format``
    now makes that mismatch dispositive at review time.
    """

    def test_server_config_block_present_with_expected_fields(self):
        """Heterogeneous config, non-None preset + tuning — full shape."""
        strong_tier = BackendTier(
            model="aws/anthropic/bedrock-claude-opus-4-7",
            backend_format=BackendFormat.ANTHROPIC,
            api_key="strong-k",
            base_url="https://inference-api.nvidia.com/v1",
            tuning=LLMBackendTuning(
                max_output_tokens=128_000,
                reasoning_effort=ReasoningEffort.HIGH,
            ),
        )
        weak_tier = BackendTier(
            model="nvidia/minimaxai/minimax-m2.7",
            backend_format=BackendFormat.OPENAI,
            api_key="weak-k",
            base_url="https://inference-api.nvidia.com/v1",
            tuning=LLMBackendTuning(
                max_output_tokens=64_000,
                reasoning_effort=ReasoningEffort.MEDIUM,
            ),
        )
        config = RandomRoutingConfig(
            strong=strong_tier, weak=weak_tier,
            strong_probability=0.75,
            preset="opus_47_minimax",
        )
        with patch.object(
            RandomRoutingLLMBackend, "_build_backend",
            side_effect=[_RecordingBackend(tag="s"), _RecordingBackend(tag="w")],
        ):
            router = RandomRoutingLLMBackend(config)

        snapshot = router.get_routing_stats()
        cfg = cast("dict[str, Any]", snapshot["_server_config"])
        assert cfg["preset"] == "opus_47_minimax"
        assert cfg["strong_probability"] == 0.75
        assert cfg["enable_stats"] is True
        # Version may be None in editable installs without metadata;
        # the key must exist either way so consumers can rely on the
        # shape without guarding each access.
        assert "switchyard_version" in cfg

        assert cfg["strong"] == {
            "model": "aws/anthropic/bedrock-claude-opus-4-7",
            "backend_format": "anthropic",
            "reasoning_effort": "high",
            "max_output_tokens": 128_000,
            "base_url": "https://inference-api.nvidia.com/v1",
            "has_api_key": True,
        }
        assert cfg["weak"] == {
            "model": "nvidia/minimaxai/minimax-m2.7",
            "backend_format": "openai",
            "reasoning_effort": "medium",
            "max_output_tokens": 64_000,
            "base_url": "https://inference-api.nvidia.com/v1",
            "has_api_key": True,
        }

    def test_preset_none_and_passthrough_tuning(self):
        """Raw-flag launch: ``preset`` is None; tuning fields are None."""
        router = _make_router()  # no preset, default LLMBackendTuning
        snapshot = router.get_routing_stats()
        cfg = cast("dict[str, Any]", snapshot["_server_config"])
        assert cfg["preset"] is None
        # Default LLMBackendTuning → both effort and budget are None.
        assert cfg["strong"]["reasoning_effort"] is None
        assert cfg["strong"]["max_output_tokens"] is None
        assert cfg["weak"]["reasoning_effort"] is None

    def test_api_key_absent_flagged_as_false(self):
        """No explicit key → ``has_api_key: False`` (never leaks the key itself)."""
        config = RandomRoutingConfig(
            strong=BackendTier(
                model="s", backend_format=BackendFormat.OPENAI,
                api_key=None, base_url=None,
            ),
            weak=BackendTier(
                model="w", backend_format=BackendFormat.OPENAI,
                api_key=None, base_url=None,
            ),
        )
        with patch.object(
            RandomRoutingLLMBackend, "_build_backend",
            side_effect=[_RecordingBackend(tag="s"), _RecordingBackend(tag="w")],
        ):
            router = RandomRoutingLLMBackend(config)
        cfg = cast("dict[str, Any]", router.get_routing_stats()["_server_config"])
        assert cfg["strong"]["has_api_key"] is False
        assert cfg["weak"]["has_api_key"] is False
        # Belt-and-braces: neither tier emits a raw ``api_key`` field
        # (the boolean ``has_api_key`` is the only acceptable surface).
        # Done with explicit key membership rather than substring match
        # since ``has_api_key`` contains ``api_key`` as a substring.
        assert "api_key" not in cfg["strong"]
        assert "api_key" not in cfg["weak"]

    def test_counters_and_config_coexist_in_one_snapshot(self):
        """Config block is returned by get_routing_stats (counters via StatsAccumulator)."""
        router = _make_router()
        snapshot = router.get_routing_stats()
        # Stats are now accumulated via StatsAccumulator/StatsLLMBackend (available
        # via /v1/stats endpoint with tier-aware grouping). RandomRoutingLLMBackend
        # now returns only the config metadata.
        assert "_server_config" in snapshot
        assert snapshot["_server_config"]["preset"] is None
        assert snapshot["_server_config"]["strong_probability"] == 0.5


# NOTE: ``stream_options.include_usage=True`` injection now lives in
# :class:`OpenAILLMBackend` itself (``_ensure_stream_usage``), covering
# every consumer of the backend — passthrough, latency-service, codex,
# claude-code launches, and random routing.  See
# ``tests/test_switchyard_v2.py::TestOpenAILLMBackend`` for the
# canonical regression tests.
