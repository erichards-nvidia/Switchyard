# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pre-built ``Switchyard`` configurations for common use cases.

Each static factory method returns a ready-to-use ``Switchyard`` with a
sensible chain preset (request processors + backend + response processors
+ translator), so callers don't have to hand-assemble the four roles for
common setups.

Example::

    from switchyard import SwitchyardRecipes, build_switchyard_app
    import uvicorn

    switchyard = SwitchyardRecipes.passthrough_recipe(
        api_key="sk-...",
        base_url="https://api.openai.com/v1",
    )
    uvicorn.run(build_switchyard_app(switchyard), port=4000)
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.lib.switchyard import Switchyard

if TYPE_CHECKING:
    from typing import Any

    from switchyard.lib.backends.llm_target import LlmTarget
    from switchyard.lib.factories.deterministic_routing import (
        DeterministicRoutingConfig,
    )
    from switchyard.lib.factories.latency_service import (
        LatencyServiceEndpoint,
    )
    from switchyard.lib.factories.oss_router import OSSRouterConfig
    from switchyard.lib.factories.plan_execute import PlanExecuteConfig
    from switchyard.lib.factories.random_routing import (
        RandomRoutingConfig,
    )
    from switchyard.lib.factories.routellm import RouteLLMConfig
    from switchyard.lib.stats_accumulator import StatsAccumulator


def _bundle_to_switchyard(
    bundle: MiddlewareBundle,
    *,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
    fallback_target_on_evict: str | None = None,
) -> Switchyard:
    """Convert a full bundle to Switchyard, appending processor middleware."""
    if bundle.backend is None or bundle.translator is None:
        missing = [
            slot
            for slot, value in (
                ("backend", bundle.backend),
                ("translator", bundle.translator),
            )
            if value is None
        ]
        raise ValueError(f"Recipe bundle requires {missing} to be set")

    request_processors = [
        *bundle.request_pipeline.processors,
        *extra_request_processors,
    ]
    response_processors = [
        *bundle.response_pipeline.processors,
        *extra_response_processors,
    ]
    return Switchyard(
        request_processors=request_processors or None,
        backend=bundle.backend,
        response_processors=response_processors or None,
        translator=bundle.translator,
        fallback_target_on_evict=fallback_target_on_evict,
    )


class SwitchyardRecipes:
    """Factory methods returning pre-configured ``Switchyard`` instances.

    Each recipe encapsulates a full V2 chain for a specific use case.
    Power users who need bespoke processor chains should drop to the raw
    ``Switchyard(...)`` constructor; recipes are the shortcut for the
    common paths.

    Example::

        switchyard = SwitchyardRecipes.passthrough_recipe(
            api_key="sk-...",
            base_url="https://api.openai.com/v1",
        )
        response = await switchyard.call(request)
    """

    # ------------------------------------------------------------------
    # Passthrough — single OpenAI-compatible backend, default translator
    # ------------------------------------------------------------------

    @staticmethod
    def passthrough_recipe(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        enable_stats: bool = True,
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Direct proxy to an OpenAI-compatible endpoint.

        Chain: dynamic OpenAI passthrough backend → ``TranslationEngine``

        Serves OpenAI Chat Completions, OpenAI Responses, and Anthropic
        Messages inbound formats simultaneously — the backend translates
        non-OpenAI requests to Chat Completions via
        :class:`TranslationEngine`, and the translator converts
        the response back to the client's original format via
        :class:`TranslationEngine`.

        Thin wrapper around :class:`PassthroughFactory` — the factory is
        the single source of truth for what a passthrough chain contains.
        This recipe just maps kwargs to a :class:`PassthroughConfig` and
        unwraps the resulting bundle into a runnable ``Switchyard``.

        Args:
            api_key: API key for the backend LLM provider.
            base_url: Base URL for the backend LLM API (include ``/v1``).
            timeout: Request timeout in seconds, forwarded to the
                Rust-owned passthrough backend.
            enable_stats: Wire stats processors + ``StatsLlmBackend``.
                Defaults to ``True`` here (recipe path) where embedded
                Python users typically want switchyard's stats endpoint;
                the factory's :class:`PassthroughConfig` defaults to
                ``False`` so config-driven hosts (NMP IGW) don't
                double-count with their own observability.
        """
        # Local import avoids loading factory registration at module import time.
        from switchyard.lib.factories.passthrough.factory import (
            PassthroughConfig,
            PassthroughFactory,
        )

        config = PassthroughConfig(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            enable_stats=enable_stats,
        )
        return _bundle_to_switchyard(
            MiddlewareBundle.from_factory(PassthroughFactory(), config),
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
        )

    @staticmethod
    def llm_target_recipe(
        target: LlmTarget,
        *,
        enable_stats: bool = True,
        stats_accumulator: StatsAccumulator | None = None,
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Direct proxy to one concrete LLM target.

        Unlike :meth:`passthrough_recipe`, this honors
        :attr:`LlmTarget.format`, so it
        can build OpenAI-compatible, Anthropic-native, or auto-resolved tiers.
        """
        from switchyard.lib.backends.multi_llm_backend import build_native_backend
        from switchyard.lib.backends.stats_llm_backend import StatsLlmBackend
        from switchyard.lib.processors.stats_request_processor import (
            StatsRequestProcessor,
        )
        from switchyard.lib.processors.stats_response_processor_accumulator import (
            StatsResponseProcessor,
        )
        from switchyard.lib.stats_accumulator import StatsAccumulator
        from switchyard_rust.translation import TranslationEngine

        stats = stats_accumulator or StatsAccumulator()
        request_processors: list[RequestProcessor] = []
        response_processors: list[ResponseProcessor] = []
        if enable_stats:
            request_processors.append(StatsRequestProcessor())
            response_processors.append(StatsResponseProcessor(stats))
        request_processors.extend(extra_request_processors)
        response_processors.extend(extra_response_processors)

        backend = build_native_backend(target)
        if enable_stats:
            backend = StatsLlmBackend(backend, stats)

        return Switchyard(
            request_processors=request_processors or None,
            backend=backend,
            response_processors=response_processors or None,
            translator=TranslationEngine(),
        )

    # ------------------------------------------------------------------
    # Latency Service — health-aware routing across many endpoints
    # ------------------------------------------------------------------

    @staticmethod
    def latency_service_recipe(
        *,
        latency_service_url: str,
        endpoints: list[LatencyServiceEndpoint],
        poll_interval_s: float = 10.0,
        poll_timeout_s: float = 5.0,
        max_retries: int = 2,
        enable_stats: bool = True,
        stats_accumulator: StatsAccumulator | None = None,
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Route across many endpoints by Latency Service health verdicts.

        Chain: ``[StatsRequestProcessor?] → LatencyServiceLLMBackend
        (+ stats wrapper if enabled) → [StatsResponseProcessor?]
        → TranslationEngine``.

        The V2 counterpart to V1's ``latency_service_routing_recipe``.
        Designed for Inference Hub deployments where a central Latency
        Service owns heartbeat probing and statistical profiling; a
        background poller inside the backend caches health verdicts so
        the request hot path never blocks on a network call.

        Like ``passthrough_recipe`` this serves OpenAI Chat Completions,
        OpenAI Responses, and Anthropic Messages inbound formats
        simultaneously — the backend translates non-OpenAI requests to
        Chat Completions via :class:`TranslationEngine`, and
        the translator converts the response back via
        :class:`TranslationEngine`.

        Args:
            latency_service_url: Base URL of the Latency Service
                (e.g. ``"http://latency-service.inference-hub.svc:8080"``).
            endpoints: LLM backends to route across.  Each must have a
                unique ``model`` — it's the routing + health-lookup key.
            poll_interval_s: Health poll interval in seconds.
            poll_timeout_s: Timeout for each health API call.
            max_retries: Max retries on a different endpoint per request.
            enable_stats: When ``True`` (default), the factory wires
                stats request/response processors and a
                ``StatsLlmBackend`` wrapper sharing one accumulator, so
                the chain contributes ``GET /metrics``, ``GET /v1/stats``,
                and the ``/v1/routing/stats`` alias via the standard
                ``get_endpoint()`` hook in :func:`build_switchyard_app`.
            stats_accumulator: Optional shared accumulator so an external
                stats endpoint and the chain land in the same bucket.
                Ignored when ``enable_stats`` is ``False``.
        """
        # Local import to avoid pulling the usage case into ``SwitchyardRecipes``
        # at module load time.
        from switchyard.lib.config import LatencyServiceBackendConfig
        from switchyard.lib.factories.latency_service import LatencyServiceFactory

        config = LatencyServiceBackendConfig(
            latency_service_url=latency_service_url,
            endpoints=endpoints,
            poll_interval_s=poll_interval_s,
            poll_timeout_s=poll_timeout_s,
            max_retries=max_retries,
            enable_stats=enable_stats,
        )
        return _bundle_to_switchyard(
            MiddlewareBundle.from_factory(
                LatencyServiceFactory(stats_accumulator=stats_accumulator),
                config,
            ),
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
        )

    # ------------------------------------------------------------------
    # Random Routing — weighted-coin routing across two tiers
    # ------------------------------------------------------------------

    @staticmethod
    def random_routing_recipe(
        config: RandomRoutingConfig,
        *,
        rng: random.Random | None = None,
        preset: str | None = None,
        stats_accumulator: StatsAccumulator | None = None,
        pre_routing_request_processors: Sequence[RequestProcessor] = (),
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Weighted-coin routing across two configured tiers.

        Chain: ``RandomRoutingRequestProcessor → MultiLlmBackend → TranslationEngine``.

        V2 equivalent of V1's ``claude_code_recipe`` random path, minus
        the RouteLLM / HuggingFace / LiteLLM stack.  The
        :class:`RandomRoutingConfig` bundles both tiers and the coin
        bias; :class:`MultiLlmBackend` dispatches each target to
        the appropriate concrete backend (``OpenAiNativeBackend`` for
        :attr:`BackendFormat.OPENAI`, ``AnthropicNativeBackend`` for
        :attr:`BackendFormat.ANTHROPIC`) internally.

        Like :meth:`passthrough_recipe` this serves OpenAI Chat
        Completions, OpenAI Responses, and Anthropic Messages inbound
        formats simultaneously — each tier's inner backend runs its own
        :class:`TranslationEngine` normalisation, so the
        picked wire format is decoupled from the inbound client format.

        Migration note: V1 ``router_type="random"`` used an inverted
        ``threshold`` (higher value = more weak traffic).  The V2
        ``RandomRoutingConfig.strong_probability`` knob has the
        intuitive polarity (higher = more strong).  To port a V1
        config: ``strong_probability = 1.0 - v1_threshold``.

        Example — tiers on the same OpenAI-compat backend::

            from switchyard import (
                BackendFormat, LlmTarget, RandomRoutingConfig,
                SwitchyardRecipes,
            )

            config = RandomRoutingConfig(
                strong=LlmTarget(
                    id="strong",
                    model="openai/openai/openai/gpt-5.2",
                    format=BackendFormat.OPENAI,
                    api_key=nvidia_api_key,
                    base_url="https://inference-api.nvidia.com/v1",
                ),
                weak=LlmTarget(
                    id="weak",
                    model="openai/nvidia/nvidia/nemotron-3-super-v3",
                    format=BackendFormat.OPENAI,
                    api_key=nvidia_api_key,
                    base_url="https://inference-api.nvidia.com/v1",
                ),
                strong_probability=0.5,
            )
            switchyard = SwitchyardRecipes.random_routing_recipe(config)

        Example — heterogeneous tiers (Anthropic-native strong +
        OpenAI-compat weak)::

            config = RandomRoutingConfig(
                strong=LlmTarget(
                    id="strong",
                    model="claude-opus-4-6",
                    format=BackendFormat.ANTHROPIC,
                    api_key=anthropic_key,
                    base_url="https://api.anthropic.com",
                ),
                weak=LlmTarget(
                    id="weak",
                    model="nvidia/moonshotai/kimi-k2.5",
                    format=BackendFormat.OPENAI,
                    api_key=nvidia_key,
                    base_url="https://inference-api.nvidia.com/v1",
                ),
                strong_probability=0.5,
            )

        Args:
            config: The full routing configuration (both tiers + coin
                bias).  Constructed via :class:`RandomRoutingConfig`.
            rng: Optional pre-seeded :class:`random.Random` for
                deriving a Rust RNG seed. Deprecated; use
                ``RandomRoutingConfig.rng_seed`` for deterministic tests
                or reproducible A/B runs. The Python RNG sequence itself
                is not preserved.
            preset: Optional name of the
                :class:`RandomRoutingPresets` factory that produced
                ``config``.  Surfaced back through
                ``GET /v1/routing/stats`` as
                ``_server_config.preset`` so saved ``stats.json``
                files self-document which shipping pair was used
                (``None`` when the router was built from raw flags).
            pre_routing_request_processors: Request processors that must run
                after stats start-time stamping but before the router mutates
                ``request.body["model"]``.
        """
        # Local import: avoids pulling the factory (and the OpenAI /
        # Anthropic SDKs via the multi-tier backend) into module load.
        # Mirrors ``passthrough_recipe``.
        from switchyard.lib.factories.random_routing.factory import (
            RandomRoutingFactory,
        )

        if preset is not None and config.preset != preset:
            config = config.model_copy(update={"preset": preset})

        # Recipe path supports a pre-built ``random.Random`` instance
        # (Python-only ergonomic for tests / reproducible A/B runs).
        # ``RandomRoutingConfig.rng_seed`` is the serializable
        # equivalent for config-driven hosts; the instance kwarg
        # is now converted to rng_seed for the factory path.
        if rng is not None:
            import warnings

            warnings.warn(
                "Passing a pre-built random.Random instance to random_routing_recipe() "
                "is deprecated. Use RandomRoutingConfig.rng_seed instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            # Sample a Rust RNG seed from the pre-built RNG and use the factory path.
            # This ensures stats processors and factory-level wiring are used.
            seed = rng.randint(0, 2**32 - 1)
            config = config.model_copy(update={"rng_seed": seed})

        return _bundle_to_switchyard(
            MiddlewareBundle.from_factory(
                RandomRoutingFactory(
                    stats_accumulator=stats_accumulator,
                    pre_routing_request_processors=pre_routing_request_processors,
                ),
                config,
            ),
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
            fallback_target_on_evict=config.fallback_target_on_evict,
        )

    @staticmethod
    def routellm_recipe(
        config: RouteLLMConfig,
        *,
        stats_accumulator: StatsAccumulator | None = None,
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Classifier-driven routing across two configured tiers.

        Chain: ``RouteLLMRequestProcessor → MultiLlmBackend → TranslationEngine``.
        The request processor loads classifier resources at component startup
        and shares them process-wide by ``router_type`` + ``classifier_model``.
        """
        from switchyard.lib.factories.routellm.factory import RouteLLMFactory

        return _bundle_to_switchyard(
            MiddlewareBundle.from_factory(
                RouteLLMFactory(stats_accumulator=stats_accumulator),
                config,
            ),
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
            fallback_target_on_evict=config.fallback_target_on_evict,
        )

    @staticmethod
    def oss_router_recipe(
        config: OSSRouterConfig,
        *,
        stats_accumulator: StatsAccumulator | None = None,
        pre_routing_request_processors: Sequence[RequestProcessor] = (),
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Routing chain steered by an external OSS-router plugin.

        Spawns the plugin subprocess at startup, calls it once per
        request to pick a target, and dispatches through Rust
        :class:`MultiLlmBackend`. The plugin is shut down with the
        rest of the chain via the standard component-lifecycle hooks.

        Chain shape::

            [StatsRequestProcessor?,
             *pre_routing_request_processors,
             PluginRoutingRequestProcessor]
                ↓
            MultiLlmBackend (+ stats wrapper if enabled)
                ↓
            [StatsResponseProcessor?, *extra_response_processors]
                ↓
            TranslationEngine

        Example::

            from switchyard import (
                BackendFormat, LlmTarget,
                OSSRouterConfig, OSSRouterTier,
                SwitchyardRecipes,
            )

            config = OSSRouterConfig(
                plugin_command=["python", "-u", "examples/oss-routers/echo_router/echo_router.py", "--tier", "weak"],
                tiers=(
                    OSSRouterTier(label="strong", tier=LlmTarget(
                        id="strong",
                        model="openai/openai/gpt-5.2",
                        format=BackendFormat.OPENAI,
                        api_key=nvidia_api_key,
                        base_url="https://integrate.api.nvidia.com/v1",
                    )),
                    OSSRouterTier(label="weak", tier=LlmTarget(
                        id="weak",
                        model="nvidia/moonshotai/kimi-k2.6",
                        format=BackendFormat.OPENAI,
                        api_key=nvidia_api_key,
                        base_url="https://integrate.api.nvidia.com/v1",
                    )),
                ),
                fallback_tier="weak",
            )
            switchyard = SwitchyardRecipes.oss_router_recipe(config)

        Args:
            config: Plugin command + tier list + safety knobs (timeouts,
                fallback tier). See :class:`OSSRouterConfig`.
            stats_accumulator: Optional shared accumulator so an external
                stats endpoint and the chain land in the same bucket.
            pre_routing_request_processors: Processors that run after
                stats start-time stamping but before the plugin call.
            extra_request_processors: Processors appended after the
                plugin call (rare — most callers want pre-routing
                processors).
            extra_response_processors: Processors appended after the
                stats response processor.
        """
        # Local import: pulls in the factory + (transitively) the
        # multi-tier backend and provider SDKs only when this recipe
        # is actually called.
        from switchyard.lib.factories.oss_router.factory import (
            OSSRouterFactory,
        )

        return _bundle_to_switchyard(
            MiddlewareBundle.from_factory(
                OSSRouterFactory(
                    stats_accumulator=stats_accumulator,
                    pre_routing_request_processors=pre_routing_request_processors,
                ),
                config,
            ),
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
            fallback_target_on_evict=config.fallback_target_on_evict,
        )

    # ------------------------------------------------------------------
    # Deterministic Routing — LLM-classifier strong/weak dispatch
    # ------------------------------------------------------------------

    @staticmethod
    def deterministic_routing_recipe(
        config: DeterministicRoutingConfig,
        *,
        stats_accumulator: StatsAccumulator | None = None,
        pre_routing_request_processors: Sequence[RequestProcessor] = (),
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Content-aware strong/weak routing via an LLM classifier.

        Chain:
        ``[Stats, *pre_routing, LLMClassifierRequestProcessor,
        SignalTierSelectorRequestProcessor]
        → DeterministicRoutingLLMBackend → [StatsResponseProcessor]
        → TranslationEngine``.

        For each inbound request the chain runs three stages before the
        dispatch backend: (1) the classifier LLM call extracts a
        profile-typed :class:`RouteDecision`; (2) the tier selector
        collapses the four abstract :class:`RouteTier` values into the
        two concrete labels (``"strong"`` / ``"weak"``) per the
        profile's tier mapping; (3) the dispatch backend forwards to
        the matching tier's Rust-native backend. Routing is content-aware,
        not a coin flip — the actual split depends on traffic mix.

        Default tier on classifier abstain / unknown label is strong
        ("fail safer, not cheaper").

        Example — the validated TB-Lite trio::

            from switchyard import (
                DeterministicRoutingPresets, SwitchyardRecipes,
            )

            config = DeterministicRoutingPresets.coding_agent_default(
                api_key=nvidia_api_key,
            )
            switchyard = SwitchyardRecipes.deterministic_routing_recipe(config)

        Args:
            config: Full deterministic-routing configuration (strong /
                weak / classifier targets, profile, classifier knobs).
                Build via :class:`DeterministicRoutingPresets` for the
                shipping bundle, or :class:`DeterministicRoutingConfig`
                for full control.
            stats_accumulator: Optional shared accumulator so an external
                stats endpoint and the chain land in the same bucket.
            pre_routing_request_processors: Processors that run after
                stats start-time stamping but before the classifier call.
            extra_request_processors: Processors appended after the tier
                selector (rare — most callers want pre-routing
                processors).
            extra_response_processors: Processors appended after the
                stats response processor.
        """
        # Local import: pulls in the factory (and transitively the
        # classifier + router primitives) only when this recipe is
        # actually called. Mirrors ``random_routing_recipe``.
        from switchyard.lib.factories.deterministic_routing.factory import (
            DeterministicRoutingFactory,
        )

        return _bundle_to_switchyard(
            MiddlewareBundle.from_factory(
                DeterministicRoutingFactory(
                    stats_accumulator=stats_accumulator,
                    pre_routing_request_processors=pre_routing_request_processors,
                ),
                config,
            ),
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
            fallback_target_on_evict=config.fallback_target_on_evict,
        )

    # ------------------------------------------------------------------
    # Plan-Execute — strong planner + weak executor pairing
    # ------------------------------------------------------------------

    @staticmethod
    def plan_execute_recipe(
        config: PlanExecuteConfig,
        *,
        stats_accumulator: StatsAccumulator | None = None,
        pre_routing_request_processors: Sequence[RequestProcessor] = (),
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Strong-planner + weak-executor pairing.

        Chain:
        ``[Stats, ReasoningEffortNormalizer, *pre_routing,
        PlanningRequestProcessor] → executor backend → [StatsResponseProcessor]
        → TranslationEngine``.

        The planner LLM call is a separate HTTP round-trip inside
        :class:`PlanningRequestProcessor` — it consumes the inbound
        conversation, emits a :class:`PlannerDecision`, and (when
        ``plan_needed=True``) prefills a ``<plan>...</plan>`` block as
        an ``assistant`` turn at the end of the executor's request
        body. The executor then continues from the plan rather than
        replanning. Cadence throttles the planner call to every
        ``cadence_n`` assistant turns (default 2).

        The cost-asymmetry is the whole point: planning is the
        high-leverage cognitive task — a bad plan poisons the run and
        no executor can recover from "step 1: do the impossible". The
        planner runs once every few turns on a strong model; the
        executor runs every turn on a cheap model. For multi-step
        agent tasks the executor cost dominates, so paying for strong
        planning + cheap execution is the right trade.

        Example — the validated coding-agent default pairing::

            from switchyard import PlanExecutePresets, SwitchyardRecipes

            config = PlanExecutePresets.coding_agent_default(
                api_key=nvidia_api_key,
            )
            switchyard = SwitchyardRecipes.plan_execute_recipe(config)

        Args:
            config: Full plan-execute configuration (planner / executor
                targets, cadence, fail-open). Build via
                :class:`PlanExecutePresets` for the shipping bundle, or
                :class:`PlanExecuteConfig` for full control.
            stats_accumulator: Optional shared accumulator so an
                external stats endpoint and the chain land in the same
                bucket.
            pre_routing_request_processors: Processors that run after
                stats start-time stamping and ``ReasoningEffortNormalizer``
                but before the planner call.
            extra_request_processors: Processors appended after the
                planner (rare — most callers want pre-routing
                processors).
            extra_response_processors: Processors appended after the
                stats response processor.
        """
        # Local import: pulls in the factory (and transitively the
        # planner primitives) only when this recipe is actually called.
        # Mirrors ``deterministic_routing_recipe``.
        from switchyard.lib.factories.plan_execute.factory import (
            PlanExecuteFactory,
        )

        return _bundle_to_switchyard(
            MiddlewareBundle.from_factory(
                PlanExecuteFactory(
                    stats_accumulator=stats_accumulator,
                    pre_routing_request_processors=pre_routing_request_processors,
                ),
                config,
            ),
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
            fallback_target_on_evict=config.fallback_target_on_evict,
        )

    # ------------------------------------------------------------------
    # Cascade — signal-driven tier picker over a strong/weak pair
    # ------------------------------------------------------------------

    @staticmethod
    def cascade_recipe(
        config: Any,
        *,
        stats_accumulator: StatsAccumulator | None = None,
        pre_routing_request_processors: Sequence[RequestProcessor] = (),
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """Signal-driven cascade routing between a strong and a weak tier.

        Chain: ``DimensionCollector → CascadeRequestProcessor →
        MultiLlmBackend(weak, strong) → TranslationEngine``.

        ``DimensionCollector`` stamps a ``ToolResultSignal`` onto the
        ``ProxyContext``; ``CascadeRequestProcessor`` runs the configured
        :class:`TierPicker` against it and sets ``ctx.selected_target`` to
        either ``"weak"`` or ``"strong"``. ``MultiLlmBackend`` dispatches on
        that, and the standard ``StatsResponseProcessor`` buckets tokens +
        cost per target — no cascade-specific stats plumbing is required.

        Args:
            config: A :class:`CascadeConfig` (or dict that validates into one).
            stats_accumulator: Optional shared accumulator. When ``None``,
                the factory keeps a per-config accumulator.
            pre_routing_request_processors: Extra request processors run
                before ``DimensionCollector`` / ``CascadeRequestProcessor``.
            extra_request_processors / extra_response_processors: Tacked
                onto the head / tail of the chain.
        """
        from switchyard.lib.factories.cascade.factory import CascadeFactory

        factory = CascadeFactory(
            stats_accumulator=stats_accumulator,
            pre_routing_request_processors=pre_routing_request_processors,
        )
        validated = factory.validate(config)
        return _bundle_to_switchyard(
            MiddlewareBundle.from_factory(factory, validated),
            extra_request_processors=extra_request_processors,
            extra_response_processors=extra_response_processors,
            fallback_target_on_evict=validated.fallback_target_on_evict,
        )

    # ------------------------------------------------------------------
    # No-Op — fixed minimal response, no real LLM call
    # ------------------------------------------------------------------

    @staticmethod
    def noop_recipe(
        *,
        extra_request_processors: Sequence[RequestProcessor] = (),
        extra_response_processors: Sequence[ResponseProcessor] = (),
    ) -> Switchyard:
        """No-Op backend: fixed ``"pong"`` response, no real LLM call.

        Intended for benchmarking proxy overhead in isolation. Every
        request — streaming or non-streaming, any inbound format — is
        answered immediately with a minimal ``ChatCompletion``/chunk
        containing ``"pong"``.

        Example::

            switchyard = SwitchyardRecipes.noop_recipe()
            uvicorn.run(build_switchyard_app(switchyard), port=4000)

        Or via the CLI by serving a routing-profiles YAML with a
        ``type: noop`` route::

            switchyard serve --routing-profiles bench.yaml --port 4000
        """
        from switchyard.lib.backends.noop_llm_backend import NoOpLLMBackend
        from switchyard_rust.translation import TranslationEngine

        return Switchyard(
            backend=NoOpLLMBackend(),
            translator=TranslationEngine(),
            request_processors=list(extra_request_processors) or None,
            response_processors=list(extra_response_processors) or None,
        )
