# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic (LLM-classifier) routing :class:`MiddlewareFactory`.

Builds the validated LLM-classifier chain as a first-class factory so the
launcher CLI, ``switchyard serve`` routing profiles, and standalone embedders
can share one chain shape.

Chain shape::

    [StatsRequestProcessor?, *pre_routing,
     LLMClassifierRequestProcessor,
     SignalTierSelectorRequestProcessor]
        → DeterministicRoutingLLMBackend (+ per-tier StatsLlmBackend if enabled)
        → [StatsResponseProcessor?]
        → TranslationEngine

The classifier emits a profile-typed :class:`RouteDecision`; the tier
selector collapses the four abstract :class:`RouteTier` values into the
two concrete labels ``"strong"`` / ``"weak"``; the deterministic backend
dispatches.

Importing this module registers ``DeterministicRoutingFactory`` under
the name ``"deterministic_routing"`` in the process-wide registry.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from pydantic import BaseModel

from switchyard.lib.backends.deterministic_routing_llm_backend import (
    DeterministicRoutingLLMBackend,
)
from switchyard.lib.backends.llm_target import LlmTarget
from switchyard.lib.factories.deterministic_routing.config import (
    DEFAULT_DETERMINISTIC_TIER_TIMEOUT_S,
    DeterministicRoutingConfig,
)
from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.lib.processors.llm_classifier import (
    LLMClassifierPresets,
    LLMClassifierProfile,
    LLMClassifierRequestProcessor,
    SignalTierSelectorRequestProcessor,
)
from switchyard.lib.processors.reasoning_effort_normalizer import (
    ReasoningEffortNormalizer,
)
from switchyard.lib.processors.stats_request_processor import (
    StatsRequestProcessor,
)
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.registry import BaseMiddlewareFactory, register
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
)
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard_rust.translation import TranslationEngine

# Concrete tier labels exposed by :class:`DeterministicRoutingLLMBackend`.
# Match the labels the profile factories produce for 2-tier setups.
_TIER_STRONG = "strong"
_TIER_WEAK = "weak"

_PROFILE_FACTORIES = {
    "general": LLMClassifierPresets.general_2_tier,
    "coding_agent": LLMClassifierPresets.coding_agent_2_tier,
    "openclaw": LLMClassifierPresets.openclaw_2_tier,
}


def _target_extra_body_for(model: str) -> dict[str, object] | None:
    """Return per-model ``extra_body`` overrides for the tier ``LlmTarget``.

    DeepSeek V4 (Flash / Pro / evals-*) on NVIDIA Inference Hub defaults
    to a chain-of-thought pass whose latency under benchmark concurrency
    blows past Hub's proxy gateway timeout. The
    ``chat_template_kwargs.enable_thinking`` hint is the only flag that
    actually disables reasoning on this hub deployment.  Pinned on the
    target so every outbound call from the tier carries it regardless of
    what the inbound caller sent. Caller-supplied ``extra_body`` wins on
    key collisions (see ``merge_target_extra_body`` in
    ``crates/switchyard-core``).
    """
    if "deepseek-v4" in model:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


def _target_extra_headers_for(model: str) -> dict[str, str] | None:
    """Return per-model ``extra_headers`` overrides for the tier ``LlmTarget``.

    DeepSeek models on NVIDIA Inference Hub need
    ``X-Inference-Priority: batch`` to route through Hub's benchmarking
    gateway (the regular gateway's ~6-minute timeout otherwise trips on
    long reasoning passes). Benign on non-benchmark traffic (Hub silently
    ignores it on tenants without evals access).
    """
    if "deepseek" in model:
        return {"X-Inference-Priority": "batch"}
    return None


def _apply_deepseek_overrides(target: LlmTarget) -> LlmTarget:
    """Layer DeepSeek-specific ``extra_body`` / ``extra_headers`` onto a target.

    Caller-supplied extras on ``target`` win — we only fill in what's
    missing. The Rust binding returns an empty dict for unset extras
    (not ``None``), so we treat empty as missing for fallback purposes
    while still preserving any explicitly-supplied keys.
    """
    default_body = _target_extra_body_for(target.model)
    default_headers = _target_extra_headers_for(target.model)
    if default_body is None and default_headers is None:
        return target

    existing_body = target.extra_body or None
    existing_headers = target.extra_headers or None
    merged_body = existing_body if existing_body is not None else default_body
    merged_headers = existing_headers if existing_headers is not None else default_headers

    if merged_body == existing_body and merged_headers == existing_headers:
        return target

    return LlmTarget(
        id=target.id,
        model=target.model,
        format=target.format,
        base_url=target.base_url,
        api_key=target.api_key,
        timeout_secs=target.endpoint.timeout_secs,
        extra_body=merged_body,
        extra_headers=merged_headers,
    )


def _apply_default_tier_timeout(
    target: LlmTarget,
    timeout_s: float | None = DEFAULT_DETERMINISTIC_TIER_TIMEOUT_S,
) -> LlmTarget:
    """Return ``target`` with the deterministic tier timeout default applied."""
    if timeout_s is None or target.endpoint.timeout_secs is not None:
        return target
    return LlmTarget(
        id=target.id,
        model=target.model,
        format=target.format,
        base_url=target.base_url,
        api_key=target.api_key,
        timeout_secs=timeout_s,
        extra_body=target.extra_body,
        extra_headers=target.extra_headers,
    )


def _resolve_profile(config: DeterministicRoutingConfig) -> LLMClassifierProfile:
    factory = _PROFILE_FACTORIES[config.profile_name]
    return factory(weak=_TIER_WEAK, strong=_TIER_STRONG)


class DeterministicRoutingFactory(BaseMiddlewareFactory[DeterministicRoutingConfig]):
    """Unified deterministic-routing factory.

    Builds a complete bundle with request pipeline (classifier + tier
    selector), backend (per-tier dispatch), response pipeline (stats),
    and translator.

    Bundle shape:
    | Slot              | DeterministicRoutingFactory |
    |-------------------| --------------------------- |
    | request_pipeline  | [Stats, *pre_routing, Classifier, TierSelector] |
    | backend           | DeterministicRoutingLLMBackend (per-tier stats wrappers) |
    | response_pipeline | [StatsResponseProcessor] |
    | translator        | TranslationEngine |
    """

    name: ClassVar[str] = "deterministic_routing"
    config_class: ClassVar[type[BaseModel]] = DeterministicRoutingConfig

    def __init__(
        self,
        *,
        stats_accumulator: StatsAccumulator | None = None,
        pre_routing_request_processors: Sequence[RequestProcessor] = (),
    ) -> None:
        self._shared_stats_accumulator = stats_accumulator
        self._pre_routing_request_processors = tuple(pre_routing_request_processors)

    def validate(self, raw: Any) -> DeterministicRoutingConfig:
        if isinstance(raw, DeterministicRoutingConfig):
            return raw
        if isinstance(raw, BaseModel):
            return DeterministicRoutingConfig(**raw.model_dump())
        if isinstance(raw, dict):
            return DeterministicRoutingConfig(**raw)
        raise TypeError(
            f"DeterministicRoutingFactory.validate() expected dict or "
            f"DeterministicRoutingConfig, got {type(raw).__name__}"
        )

    def _stats_accumulator(self, config: DeterministicRoutingConfig) -> StatsAccumulator:
        if self._shared_stats_accumulator is not None:
            return self._shared_stats_accumulator
        cache: dict[int, StatsAccumulator] = self.__dict__.setdefault(
            "_accumulator_cache", {},
        )
        return cache.setdefault(id(config), StatsAccumulator())

    # ------------------------------------------------------------------
    # Part-builders
    # ------------------------------------------------------------------

    def build_request_pipeline(
        self, config: DeterministicRoutingConfig,
    ) -> RequestPipeline:
        processors: list[RequestProcessor] = []
        if config.enable_stats:
            processors.append(StatsRequestProcessor())
        # Normalize unsupported ``reasoning_effort`` values (Claude Code's
        # ``/effort xhigh`` setting in particular) before they reach the
        # upstream. Runs after stats start-time stamping but before the
        # classifier so the normalized value also reaches the classifier
        # call's request summary.
        processors.append(ReasoningEffortNormalizer())
        processors.extend(self._pre_routing_request_processors)

        profile = _resolve_profile(config)
        classifier_config = profile.make_classifier_config(
            model=config.classifier.model,
            api_key=config.classifier.api_key,
            base_url=config.classifier.base_url,
            timeout_s=config.classifier_timeout_s,
            fail_open=config.classifier_fail_open,
            recent_turn_window=config.classifier_recent_turn_window,
        )
        # The classifier processor writes a `classifier_signals=...` line
        # to stderr per request when this flag is True. Fine for the
        # benchmark server (stderr captured to a per-run log file), but
        # the launcher path shares stderr with the spawned agent's TUI,
        # so these bleed into the terminal rendering. Suppress here; the
        # tier-distribution audit lives on `/v1/routing/stats` and
        # `ctx.metadata[CTX_DETERMINISTIC_TIER_DECISION]` either way.
        classifier_config = classifier_config.model_copy(
            update={"dump_signals_to_stderr": False},
        )
        stats = self._stats_accumulator(config) if config.enable_stats else None
        classifier_processor = LLMClassifierRequestProcessor(
            classifier_config,
            signal_schema=profile.signal_schema,
            stats_accumulator=stats,
        )
        tier_selector = SignalTierSelectorRequestProcessor(
            profile.make_tier_selector_config(
                min_confidence=config.classifier_min_confidence,
            ),
        )
        processors.extend([classifier_processor, tier_selector])
        return RequestPipeline(processors)

    def build_response_pipeline(
        self, config: DeterministicRoutingConfig,
    ) -> ResponsePipeline:
        processors: list[ResponseProcessor] = []
        if config.enable_stats:
            processors.append(StatsResponseProcessor(self._stats_accumulator(config)))
        return ResponsePipeline(processors)

    def build_backend(self, config: DeterministicRoutingConfig) -> LLMBackend:
        # Lazy-imported so the slim-install gate (no Rust core / no
        # provider SDKs) still gets through module load on `--help`.
        from switchyard.lib.backends.anthropic_cache_breakpoint_backend import (
            maybe_wrap_anthropic_cache,
        )
        from switchyard.lib.backends.multi_llm_backend import (
            build_native_backend,
            resolve_llm_target,
        )
        from switchyard.lib.backends.stats_llm_backend import StatsLlmBackend

        # Resolve format='auto' once here (after the tier-timeout + deepseek
        # overrides) so we can both build the native backend and decide whether
        # to cache-wrap it (a second resolve on a concrete target is a no-op,
        # so no extra endpoint probe).
        strong_target = resolve_llm_target(
            _apply_deepseek_overrides(
                _apply_default_tier_timeout(config.strong, config.tier_timeout_s),
            ),
        )
        weak_target = resolve_llm_target(
            _apply_deepseek_overrides(
                _apply_default_tier_timeout(config.weak, config.tier_timeout_s),
            ),
        )

        strong_backend: LLMBackend = build_native_backend(strong_target)
        weak_backend: LLMBackend = build_native_backend(weak_target)

        if config.enable_stats:
            stats = self._stats_accumulator(config)
            strong_backend = StatsLlmBackend(strong_backend, stats)
            weak_backend = StatsLlmBackend(weak_backend, stats)

        # Cache-wrap Anthropic tiers outermost — after StatsLlmBackend, which
        # requires a Rust-native inner backend. This injects prompt-cache
        # breakpoints even when the inbound client (Codex / OpenAI) sent none.
        strong_backend = maybe_wrap_anthropic_cache(strong_backend, strong_target)
        weak_backend = maybe_wrap_anthropic_cache(weak_backend, weak_target)

        # Default tier on classifier abstain / unknown label is strong —
        # "fail safer, not cheaper" matches the benchmark posture.
        return DeterministicRoutingLLMBackend(
            tiers={
                _TIER_STRONG: (strong_backend, strong_target.model),
                _TIER_WEAK: (weak_backend, weak_target.model),
            },
            default_tier=_TIER_STRONG,
        )

    def build_translator(
        self, config: DeterministicRoutingConfig,  # noqa: ARG002
    ) -> TranslationEngine:
        return TranslationEngine()


def _bundle_from_config(config: DeterministicRoutingConfig) -> MiddlewareBundle:
    """Convenience for :meth:`SwitchyardRecipes.deterministic_routing_recipe`."""
    return MiddlewareBundle.from_factory(DeterministicRoutingFactory(), config)


register(DeterministicRoutingFactory())
