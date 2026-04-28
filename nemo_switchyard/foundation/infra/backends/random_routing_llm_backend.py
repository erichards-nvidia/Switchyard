"""``LLMBackend`` that routes across two inner tiers by rolling a weighted dice.

Subclass of :class:`MultiLLMBackend` with random-routing-specific additions:

* Construction from a :class:`RandomRoutingConfig` value (turning each
  :class:`BackendTier` into the appropriate concrete inner
  :class:`LLMBackend` via :meth:`_build_backend`).
* Coin-flip pick in :meth:`_pick_tier` (one ``rng.random() <
  strong_probability`` per request).
* Stats tracking via :class:`RoutingStats` with per-tier + per-model counters.
* ``_server_config_dict`` with random-routing-specific knobs
  (``preset``, ``strong_probability``, tier details).
* Streaming usage taps and per-format usage recording.
* ``/v1/routing/stats`` HTTP endpoint via :meth:`get_endpoint`.

Chain integration::

    [RequestProcessor*] → RandomRoutingLLMBackend → [ResponseProcessor*] → ResponseTranslator

Inbound format translation stays in each tier's inner backend — they
each run their own :meth:`ChatRequestTranslationEngine.to_any_of`
normalisation at the top of ``call()``, so this router never touches
request bodies beyond rewriting ``request.body["model"]`` to the picked
tier's model.

See ``docs/random_routing_v2_design.md`` for the full design.
"""

from __future__ import annotations

import logging
import random
import threading
from typing import TYPE_CHECKING, Any

from nemo_switchyard.foundation.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicStreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.openai_responses import (
    ResponsesApiChatResponse,
    ResponsesApiStreamingChatResponse,
)
from nemo_switchyard.foundation.infra.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)
from nemo_switchyard.foundation.infra.backends.multi_llm_backend import MultiLLMBackend
from nemo_switchyard.foundation.infra.factories.random_routing import (
    RandomRoutingConfig,
)
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_stats import (
    RoutingStats,
)

if TYPE_CHECKING:
    from anthropic.types import RawMessageStreamEvent
    from openai.types.chat import ChatCompletionChunk
    from openai.types.responses import ResponseStreamEvent

    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.foundation.chat_request.base import ChatRequest
    from nemo_switchyard.foundation.chat_response.base import ChatResponse
    from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

log = logging.getLogger(__name__)


class RandomRoutingLLMBackend(MultiLLMBackend):
    """Weighted-coin LLM router across two inner ``LLMBackend`` tiers.

    Built from a :class:`RandomRoutingConfig`. On construction the
    router turns each :class:`BackendTier` into the appropriate
    concrete inner backend via :meth:`_build_backend` — one
    fresh client instance per tier, so strong and weak can have
    independent ``api_key`` / ``base_url`` / wire format.

    Per-request flow (inherited from :class:`MultiLLMBackend`):

    1. :meth:`_pick_tier` draws ``rng.random()`` and returns
       ``"strong"`` when below :attr:`RandomRoutingConfig.strong_probability`.
    2. Base class rewrites ``request.body["model"]`` to the picked
       tier's model, stamps ``ctx.metadata`` with the tier label and
       picked model, records the routing decision, and delegates to
       the inner backend.
    3. Base class taps the response for usage stats (handles all six
       streaming + non-streaming :class:`ChatResponse` variants).

    Args:
        config: The full routing configuration (both tiers + coin
            bias + ``enable_stats``). All validation —
            ``strong_probability`` range, non-empty ``model`` —
            happens on the config's ``__post_init__`` so
            misconfigurations fail at config construction rather than
            at backend construction.
        rng: Optional pre-seeded :class:`random.Random` for
            deterministic tests. When ``None``, a fresh per-instance
            :class:`random.Random` is constructed so tests don't
            collide on the module-level RNG.
        preset: Optional name of the :class:`RandomRoutingPresets`
            factory that produced ``config``. Surfaced back through
            :meth:`get_routing_stats` under ``_server_config.preset``
            so post-run review of a saved ``stats.json`` can tell at a
            glance which shipping model pair (if any) was used.
            ``None`` when the router was built from raw flags.
    """

    def __init__(
        self,
        config: RandomRoutingConfig,
        *,
        rng: random.Random | None = None,
    ) -> None:
        strong_backend = self._build_backend(config.strong)
        weak_backend = self._build_backend(config.weak)

        super().__init__(
            tiers={
                "strong": (strong_backend, config.strong.model),
                "weak": (weak_backend, config.weak.model),
            },
        )

        self._config = config
        self._preset = config.preset
        self._enable_stats = config.enable_stats

        # Pre-built ``Random`` instance wins over ``config.rng_seed``
        # — the instance kwarg is the Python escape hatch for tests
        # that need to inject specific RNG state. Config-driven hosts
        # use ``rng_seed`` because instances don't serialize.
        if rng is not None:
            self._rng = rng
        elif config.rng_seed is not None:
            self._rng = random.Random(config.rng_seed)
        else:
            self._rng = random.Random()

        log.info(
            "RandomRoutingLLMBackend: strong=%s[%s], weak=%s[%s], "
            "p_strong=%.3f, stats=%s",
            config.strong.model, config.strong.backend_format.value,
            config.weak.model, config.weak.backend_format.value,
            config.strong_probability,
            "on" if config.enable_stats else "off",
        )

    # ------------------------------------------------------------------
    # Back-compat attribute shims — pre-MultiLLMBackend tests reach into
    # ``._strong_backend`` / ``._weak_backend`` to patch inner clients.
    # ------------------------------------------------------------------

    @property
    def _strong_backend(self) -> LLMBackend:
        return self._backends["strong"]

    @_strong_backend.setter
    def _strong_backend(self, value: LLMBackend) -> None:
        self._backends["strong"] = value

    @property
    def _weak_backend(self) -> LLMBackend:
        return self._backends["weak"]

    @_weak_backend.setter
    def _weak_backend(self, value: LLMBackend) -> None:
        self._backends["weak"] = value

    # ------------------------------------------------------------------
    # Subclass extension points
    # ------------------------------------------------------------------

    def _pick_tier(self, ctx: ProxyContext, request: ChatRequest) -> str:  # noqa: ARG002
        """Coin-flip tier choice. Strict ``<`` so p=0.0 always picks weak."""
        tier = "strong" if self._rng.random() < self._config.strong_probability else "weak"

        # Set metadata key for tier attribution (used by StatsLLMBackend + StatsResponseProcessor
        # to track per-tier usage via StatsAccumulator).
        ctx.metadata["_random_routing_tier"] = tier

        return tier

    def _on_response(
        self, ctx: ProxyContext, response: ChatResponse, tier: str, model: str,
    ) -> None:
        """Response hook (stats handled by StatsLLMBackend + StatsResponseProcessor)."""
        pass

    def _server_config_dict(self) -> dict[str, Any]:
        """Augment base config with random-routing-specific fields.

        The ``_server_config`` block on stats.json is the single most
        useful postmortem artifact — answers "what was each tier
        running under" without re-deriving from CLI flags or git
        history. ``api_key`` is deliberately omitted (writes are
        sometimes committed to repos); ``has_api_key`` is the
        lossless-enough proxy.
        """
        try:
            from importlib.metadata import PackageNotFoundError, version
            switchyard_version: str | None = version("nemo-switchyard")
        except (ImportError, PackageNotFoundError):
            switchyard_version = None

        def _tier(tier: BackendTier) -> dict[str, Any]:
            tuning = tier.tuning
            effort = (
                tuning.reasoning_effort.value
                if tuning.reasoning_effort is not None
                else None
            )
            return {
                "model": tier.model,
                "backend_format": tier.backend_format.value,
                "reasoning_effort": effort,
                "max_output_tokens": tuning.max_output_tokens,
                "base_url": tier.base_url,
                "has_api_key": tier.api_key is not None,
            }

        return {
            "preset": self._preset,
            "strong_probability": self._config.strong_probability,
            "enable_stats": self._config.enable_stats,
            "switchyard_version": switchyard_version,
            "strong": _tier(self._config.strong),
            "weak": _tier(self._config.weak),
        }

    # ------------------------------------------------------------------
    # Public stats API
    # ------------------------------------------------------------------

    def get_routing_stats(self) -> dict[str, object]:
        """Return server config metadata.

        Note: per-tier stats are now accumulated by StatsLLMBackend + StatsAccumulator
        and exposed via the generic /v1/stats endpoint with tier-aware grouping.
        """
        return {"_server_config": self._server_config_dict()}

    def reset_routing_stats(self) -> None:
        """No-op: per-tier stats are reset via StatsAccumulator.reset()."""
        pass

    def get_endpoint(self) -> NemoSwitchyardEndpoint | None:
        """Contribute the ``/v1/routing/stats`` HTTP endpoint.

        Returns ``None`` when ``enable_stats`` is ``False`` so a
        health-probe-only server surface stays clean.
        """
        if not self._enable_stats:
            return None
        from nemo_switchyard.server.endpoints.routing_stats_endpoint import (
            RoutingStatsEndpoint,
        )
        return RoutingStatsEndpoint(self)

    # ------------------------------------------------------------------
    # Usage recording — dispatches on ChatResponse subclass
    # ------------------------------------------------------------------

    def _attach_usage_recording(
        self, response: ChatResponse, model: str, tier: str,
    ) -> None:
        """Record usage for *response*, or install a tap on the stream.

        Non-streaming: extract usage from the SDK body immediately
        and commit to the stats under the lock.

        Streaming: install a ``tap()`` that buffers per-chunk state
        and commits once a usage-bearing chunk arrives. The tap is
        idempotent — for Anthropic, ``RawMessageDeltaEvent.usage``
        reports cumulative output tokens over the life of the stream,
        so we keep the **last** observation and record it once at
        stream end. For OpenAI, ``stream_options.include_usage=True``
        causes the SDK to emit exactly one usage-bearing chunk at the
        end, so we record the first (and only) non-None reading.
        """
        if isinstance(response, CompletionChatResponse):
            self._record_openai_chat_usage(response, model, tier)
            return
        if isinstance(response, ResponsesApiChatResponse):
            self._record_openai_responses_usage(response, model, tier)
            return
        if isinstance(response, AnthropicChatResponse):
            self._record_anthropic_usage(response, model, tier)
            return
        if isinstance(response, StreamingChatResponse):
            self._install_openai_chat_stream_tap(response, model, tier)
            return
        if isinstance(response, ResponsesApiStreamingChatResponse):
            self._install_openai_responses_stream_tap(response, model, tier)
            return
        if isinstance(response, AnthropicStreamingChatResponse):
            self._install_anthropic_stream_tap(response, model, tier)
            return

        log.debug(
            "%s: skipping usage recording for unknown response type %s",
            type(self).__name__, type(response).__name__,
        )

    # -- Non-streaming extractors --------------------------------------

    def _record_openai_chat_usage(
        self, response: CompletionChatResponse, model: str, tier: str,
    ) -> None:
        usage = getattr(response.body, "usage", None)
        if usage is None:
            return
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        cached = 0
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        if prompt_details is not None:
            cached = getattr(prompt_details, "cached_tokens", 0) or 0
        self._commit_usage(
            model, tier,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
        )

    def _record_openai_responses_usage(
        self, response: ResponsesApiChatResponse, model: str, tier: str,
    ) -> None:
        usage = getattr(response.body, "usage", None)
        if usage is None:
            return
        prompt = getattr(usage, "input_tokens", 0) or 0
        completion = getattr(usage, "output_tokens", 0) or 0
        cached = 0
        in_details = getattr(usage, "input_tokens_details", None)
        if in_details is not None:
            cached = getattr(in_details, "cached_tokens", 0) or 0
        self._commit_usage(
            model, tier,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
        )

    def _record_anthropic_usage(
        self, response: AnthropicChatResponse, model: str, tier: str,
    ) -> None:
        """Anthropic's three input counters are siblings (not parent/child).

        ``input_tokens`` = fresh; ``cache_creation_input_tokens`` =
        cache writes (1.25× base price); ``cache_read_input_tokens`` =
        cache reads (0.1× base price). To align with OpenAI-shaped
        ``prompt_tokens`` semantics (total billed input) we sum all
        three.
        """
        usage = getattr(response.body, "usage", None)
        if usage is None:
            return
        input_tok = getattr(usage, "input_tokens", 0) or 0
        cache_create = getattr(usage, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        completion = getattr(usage, "output_tokens", 0) or 0
        self._commit_usage(
            model, tier,
            prompt_tokens=input_tok + cache_create + cache_read,
            completion_tokens=completion,
            cached_tokens=cache_read,
            cache_creation_tokens=cache_create,
        )

    # -- Streaming tap installers --------------------------------------

    def _install_openai_chat_stream_tap(
        self, response: StreamingChatResponse, model: str, tier: str,
    ) -> None:
        committed = {"done": False}

        async def tap(chunk: ChatCompletionChunk) -> None:
            if committed["done"]:
                return
            usage = getattr(chunk, "usage", None)
            if usage is None:
                return
            prompt = getattr(usage, "prompt_tokens", 0) or 0
            completion = getattr(usage, "completion_tokens", 0) or 0
            cached = 0
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            if prompt_details is not None:
                cached = getattr(prompt_details, "cached_tokens", 0) or 0
            self._commit_usage(
                model, tier,
                prompt_tokens=prompt,
                completion_tokens=completion,
                cached_tokens=cached,
            )
            committed["done"] = True

        response.stream.tap(tap)

    def _install_openai_responses_stream_tap(
        self, response: ResponsesApiStreamingChatResponse,
        model: str, tier: str,
    ) -> None:
        committed = {"done": False}

        async def tap(event: ResponseStreamEvent) -> None:
            if committed["done"]:
                return
            inner = getattr(event, "response", None)
            if inner is None:
                return
            usage = getattr(inner, "usage", None)
            if usage is None:
                return
            prompt = getattr(usage, "input_tokens", 0) or 0
            completion = getattr(usage, "output_tokens", 0) or 0
            cached = 0
            in_details = getattr(usage, "input_tokens_details", None)
            if in_details is not None:
                cached = getattr(in_details, "cached_tokens", 0) or 0
            self._commit_usage(
                model, tier,
                prompt_tokens=prompt,
                completion_tokens=completion,
                cached_tokens=cached,
            )
            committed["done"] = True

        response.stream.tap(tap)

    def _install_anthropic_stream_tap(
        self, response: AnthropicStreamingChatResponse,
        model: str, tier: str,
    ) -> None:
        """Tap that accumulates Anthropic streaming usage.

        ``message_start`` carries initial input + cache counters;
        ``message_delta`` carries cumulative output and may update
        cache counters; ``message_stop`` is the contract "no further
        chunks". We commit on ``message_stop`` using the latest
        observation of each field.
        """
        acc: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        committed = {"done": False}

        def _merge(usage: object) -> None:
            for key in acc:
                value = getattr(usage, key, None)
                if isinstance(value, int):
                    acc[key] = value

        async def tap(event: RawMessageStreamEvent) -> None:
            if committed["done"]:
                return
            event_type = getattr(event, "type", None)
            if event_type == "message_start":
                msg = getattr(event, "message", None)
                if msg is not None:
                    usage = getattr(msg, "usage", None)
                    if usage is not None:
                        _merge(usage)
                return
            if event_type == "message_delta":
                usage = getattr(event, "usage", None)
                if usage is not None:
                    _merge(usage)
                return
            if event_type == "message_stop":
                input_tok = acc["input_tokens"]
                cache_create = acc["cache_creation_input_tokens"]
                cache_read = acc["cache_read_input_tokens"]
                completion = acc["output_tokens"]
                self._commit_usage(
                    model, tier,
                    prompt_tokens=input_tok + cache_create + cache_read,
                    completion_tokens=completion,
                    cached_tokens=cache_read,
                    cache_creation_tokens=cache_create,
                )
                committed["done"] = True

        response.stream.tap(tap)

    # -- Lock-protected commit -----------------------------------------

    def _commit_usage(
        self,
        model: str,
        tier: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> None:
        """No-op: usage is recorded by StatsResponseProcessor + StatsAccumulator."""
        pass

    # ------------------------------------------------------------------
    # Tier-backend construction (dispatches on BackendFormat)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_backend(tier: BackendTier) -> LLMBackend:
        """Build the concrete inner ``LLMBackend`` for a tier.

        Dispatches on :attr:`BackendTier.backend_format`:

        * :attr:`BackendFormat.OPENAI` → :class:`OpenAILLMBackend`
          wrapping a fresh :class:`OpenAILLMClient`. Hits
          ``POST /v1/chat/completions``.
        * :attr:`BackendFormat.ANTHROPIC` →
          :class:`AnthropicNativeLLMBackend` wrapping a fresh
          :class:`AsyncAnthropic` client. ``base_url`` has its
          trailing ``/v1`` stripped via :func:`strip_v1_suffix`
          because the Anthropic SDK appends ``/v1/messages`` itself.

        Local imports keep module load cost low and avoid pulling in
        the OpenAI / Anthropic SDKs when callers only use the enum /
        dataclass.
        """
        if tier.backend_format is BackendFormat.OPENAI:
            from nemo_switchyard.core.llm_client import OpenAILLMClient
            from nemo_switchyard.foundation.infra.backends.openai_llm_backend import (
                OpenAILLMBackend,
            )

            return OpenAILLMBackend(
                OpenAILLMClient(
                    api_key=tier.api_key,
                    base_url=tier.base_url,
                    timeout=tier.timeout,
                ),
                tuning=tier.tuning,
            )

        if tier.backend_format is BackendFormat.ANTHROPIC:
            from anthropic import AsyncAnthropic

            from nemo_switchyard.foundation.infra.backends.anthropic_messages_probe import (
                strip_v1_suffix,
            )
            from nemo_switchyard.foundation.infra.backends.anthropic_native_llm_backend import (
                AnthropicNativeLLMBackend,
            )

            # ``AsyncAnthropic`` rejects ``base_url=None`` /
            # ``timeout=None`` on some older SDK versions — pass only
            # args the caller explicitly set.
            base_url = (
                strip_v1_suffix(tier.base_url)
                if tier.base_url is not None
                else None
            )
            if base_url is None and tier.timeout is None:
                client = AsyncAnthropic(api_key=tier.api_key)
            elif base_url is not None and tier.timeout is None:
                client = AsyncAnthropic(
                    api_key=tier.api_key, base_url=base_url,
                )
            elif base_url is None and tier.timeout is not None:
                client = AsyncAnthropic(
                    api_key=tier.api_key, timeout=tier.timeout,
                )
            else:
                client = AsyncAnthropic(
                    api_key=tier.api_key,
                    base_url=base_url,
                    timeout=tier.timeout,
                )
            return AnthropicNativeLLMBackend(client, tuning=tier.tuning)

        raise ValueError(
            f"Unsupported backend_format: {tier.backend_format!r}"
        )
