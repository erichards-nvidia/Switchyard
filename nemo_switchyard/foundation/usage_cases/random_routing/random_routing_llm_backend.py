"""``LLMBackend`` that routes across two inner tiers by rolling a weighted dice.

V2 counterpart to V1's ``NemoSwitchyardRouteLLMStrategy`` with
``router_type="random"``, minus the RouteLLM ``Controller`` +
HuggingFace + LiteLLM stack.  Configuration is the single
:class:`RandomRoutingConfig` value: strong tier + weak tier + coin
bias, where each tier picks its own wire format via
:class:`BackendFormat`.  The router builds the right inner
:class:`LLMBackend` per tier internally (``OpenAILLMBackend`` for
:attr:`BackendFormat.OPENAI`, ``AnthropicNativeLLMBackend`` for
:attr:`BackendFormat.ANTHROPIC`) so strong and weak can speak different
wire formats without the caller touching either SDK directly.

Chain integration::

    [RequestProcessor*] → RandomRoutingLLMBackend → [ResponseProcessor*] → ResponseTranslator

Routing decision is one ``rng.random() < strong_probability``
comparison per request.  On pick, the router rewrites
``request.body["model"]`` to the tier's ``model``, tags
``ctx.metadata`` with the tier label (``"strong"`` / ``"weak"``) and
the picked model, records the routing decision into the embedded
:class:`RoutingStats`, then delegates ``(ctx, request)`` to the
picked tier's inner backend unchanged.  After the inner call returns
it extracts usage (handling OpenAI Chat, OpenAI Responses, and
Anthropic Messages shapes — including the three-bucket Anthropic
cache accounting — and for streaming responses installs a
``tap()``-based accumulator that records usage when a usage-bearing
chunk arrives).

Stats are exposed over HTTP at ``GET /v1/routing/stats`` and reset
via ``POST /v1/routing/stats/reset`` — the server mounts the route
automatically through :meth:`get_endpoint` when the backend is part
of a :class:`SwitchyardV2` chain.  Disable with
``RandomRoutingConfig.enable_stats=False``.

See ``docs/random_routing_v2_design.md`` for the full design.
"""

from __future__ import annotations

import logging
import random
import threading
from typing import TYPE_CHECKING

from nemo_switchyard.foundation.chat_request.base import ChatRequestType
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
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_config import (
    BackendFormat,
    RandomRoutingConfig,
    RandomRoutingTier,
)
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


class RandomRoutingLLMBackend(LLMBackend):
    """Weighted-coin LLM router across two inner ``LLMBackend`` tiers.

    Built from a :class:`RandomRoutingConfig`.  On construction the
    router turns each :class:`RandomRoutingTier` into the appropriate
    concrete inner backend via :meth:`_build_backend` — one fresh
    client instance per tier, so strong and weak can have independent
    ``api_key`` / ``base_url`` / wire format.

    On every :meth:`call`:

    1. Draw ``rng.random()``.  Strictly less than
       :attr:`RandomRoutingConfig.strong_probability` picks the strong
       tier; otherwise weak.
    2. Rewrite ``request.body["model"]`` to the picked tier's
       :attr:`RandomRoutingTier.model`.
    3. Stash routing metadata on ``ctx.metadata``:

       * ``"_random_routing_tier"`` — ``"strong"`` or ``"weak"``
         (positional, based on which side of the coin toss we landed
         on).
       * ``"_proxy_actual_model"`` — the picked tier's model.

    4. Record the routing decision (request count) on the embedded
       :class:`RoutingStats`.
    5. Delegate ``(ctx, request)`` to the picked tier's inner backend
       unchanged.  The inner backend runs its own
       :meth:`ChatRequestTranslationEngine.to_any_of` normalisation at
       the top of its ``call()``, so inbound format translation stays
       where it belongs.
    6. Extract token usage from the response (non-streaming) or
       install a ``tap()`` that extracts it when a usage-bearing
       chunk arrives (streaming).  Format-specific: handles OpenAI
       Chat's ``prompt_tokens_details``, Responses API's
       ``input_tokens_details``, and Anthropic's three-sibling cache
       model (``input_tokens`` + ``cache_creation_input_tokens`` +
       ``cache_read_input_tokens``).

    :attr:`supported_request_types` returns every known
    :class:`ChatRequestType` value — the router itself is
    format-agnostic; normalisation is the inner tier's problem.

    Args:
        config: The full routing configuration (both tiers + coin
            bias + ``enable_stats``).  All validation —
            ``strong_probability`` range, non-empty ``model`` —
            happens on the config's ``__post_init__`` so
            misconfigurations fail at config construction rather than
            at backend construction.
        rng: Optional pre-seeded :class:`random.Random` for
            deterministic tests.  When ``None``, a fresh per-instance
            :class:`random.Random` is constructed so tests don't
            collide on the module-level RNG.
        preset: Optional name of the :class:`RandomRoutingPresets`
            factory that produced ``config``.  Purely informational —
            surfaced back through :meth:`get_routing_stats` under
            ``_server_config.preset`` so post-run review of a saved
            ``stats.json`` can tell at a glance which shipping model
            pair (if any) was used.  ``None`` when the router was
            built from raw flags.
    """

    def __init__(
        self,
        config: RandomRoutingConfig,
        *,
        rng: random.Random | None = None,
        preset: str | None = None,
    ) -> None:
        self._config = config
        self._preset = preset
        self._strong_backend = self._build_backend(config.strong)
        self._weak_backend = self._build_backend(config.weak)
        self._rng = rng if rng is not None else random.Random()

        # Stats state.  Always constructed — honouring ``enable_stats``
        # only on the record path keeps the ``get_routing_stats()``
        # contract intact (callers always get a valid snapshot,
        # possibly all zeros).  The lock is a ``threading.Lock``
        # rather than ``asyncio.Lock`` because the critical sections
        # are bounded integer increments and a sync lock works from
        # both the async call path and the sync-during-debug path.
        self._stats = RoutingStats(
            strong_model=config.strong.model,
            weak_model=config.weak.model,
        )
        self._stats_lock = threading.Lock()

        log.info(
            "RandomRoutingLLMBackend: strong=%s[%s], weak=%s[%s], "
            "p_strong=%.3f, stats=%s",
            config.strong.model, config.strong.backend_format.value,
            config.weak.model, config.weak.backend_format.value,
            config.strong_probability,
            "on" if config.enable_stats else "off",
        )

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        """Accept any inbound format — the inner backend normalises."""
        return list(ChatRequestType)

    # ------------------------------------------------------------------
    # Backend construction (dispatches on BackendFormat)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_backend(tier: RandomRoutingTier) -> LLMBackend:
        """Build the concrete inner ``LLMBackend`` for a tier.

        Dispatches on :attr:`RandomRoutingTier.backend_format`:

        * :attr:`BackendFormat.OPENAI` →
          :class:`OpenAILLMBackend` wrapping a fresh
          :class:`OpenAILLMClient`.
        * :attr:`BackendFormat.ANTHROPIC` →
          :class:`AnthropicNativeLLMBackend` wrapping a fresh
          :class:`AsyncAnthropic` client.  ``base_url`` has its
          trailing ``/v1`` stripped via
          :func:`strip_v1_suffix` because the Anthropic SDK appends
          ``/v1/messages`` itself — matches the behaviour of
          ``launch_claude._build_switchyard_native``.

        Local imports keep the module import cost low and avoid
        pulling in the OpenAI / Anthropic SDKs when callers only use
        the enum / dataclass.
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
            # args the caller explicitly set.  Writing four concrete
            # branches keeps mypy's ``disallow_any_explicit`` happy
            # without an intermediate ``dict[str, Any]``.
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

    # ------------------------------------------------------------------
    # Request path
    # ------------------------------------------------------------------

    async def call(
        self, ctx: ProxyContext, request: ChatRequest,
    ) -> ChatResponse:
        use_strong = self._rng.random() < self._config.strong_probability
        tier = self._config.strong if use_strong else self._config.weak
        backend = (
            self._strong_backend if use_strong else self._weak_backend
        )
        tier_label = "strong" if use_strong else "weak"

        # Every ``ChatRequest`` subclass exposes a top-level
        # ``body["model"]`` via its provider ``TypedDict``.  The
        # abstract base doesn't declare ``body``, so mypy can't see it
        # — same pattern as ``_ModelRewriteRequestProcessor`` in
        # ``claude_code_launcher.py``.
        request.body["model"] = tier.model  # type: ignore[attr-defined]

        ctx.metadata["_random_routing_tier"] = tier_label
        ctx.metadata["_proxy_actual_model"] = tier.model

        log.debug(
            "RandomRoutingLLMBackend: picked tier=%s model=%s format=%s",
            tier_label, tier.model, tier.backend_format.value,
        )

        if self._config.enable_stats:
            with self._stats_lock:
                self._stats.record_decision(tier.model, tier_label)

        response = await backend.call(ctx, request)

        if self._config.enable_stats:
            self._attach_usage_recording(response, tier.model, tier_label)

        return response

    # ------------------------------------------------------------------
    # Usage extraction — dispatches on ChatResponse subclass
    # ------------------------------------------------------------------

    def _attach_usage_recording(
        self, response: ChatResponse, model: str, tier: str,
    ) -> None:
        """Record usage for *response*, or install a tap on the stream.

        Non-streaming: extract usage from the SDK body immediately
        and commit to the stats under the lock.

        Streaming: install a ``tap()`` that buffers per-chunk state
        and commits once a usage-bearing chunk arrives.  The tap is
        idempotent — for Anthropic, ``RawMessageDeltaEvent.usage``
        reports cumulative output tokens over the life of the stream,
        so we keep the **last** observation and record it once at
        stream end.  For OpenAI, ``stream_options.include_usage=True``
        causes the SDK to emit exactly one usage-bearing chunk at the
        end, so we can record the first (and only) non-None reading.
        """
        # --- Non-streaming responses ---
        if isinstance(response, CompletionChatResponse):
            self._record_openai_chat_usage(response, model, tier)
            return
        if isinstance(response, ResponsesApiChatResponse):
            self._record_openai_responses_usage(response, model, tier)
            return
        if isinstance(response, AnthropicChatResponse):
            self._record_anthropic_usage(response, model, tier)
            return

        # --- Streaming responses: install a tap ---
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
            "RandomRoutingLLMBackend: skipping usage recording for "
            "unknown response type %s", type(response).__name__,
        )

    # -- Non-streaming extractors --------------------------------------

    def _record_openai_chat_usage(
        self, response: CompletionChatResponse, model: str, tier: str,
    ) -> None:
        """Record usage from an OpenAI Chat Completions response.

        Reads the canonical OpenAI shape:
        ``usage.prompt_tokens`` (includes cached),
        ``usage.completion_tokens``,
        ``usage.prompt_tokens_details.cached_tokens``.  OpenAI has no
        cache-creation counter so ``cache_creation_tokens`` stays 0.
        """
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
        """Record usage from an OpenAI Responses API response.

        Responses API renames the counters (``input_tokens`` /
        ``output_tokens`` instead of prompt / completion) **and**
        renames the detail nests (``input_tokens_details`` /
        ``output_tokens_details``).  V1 RouteLLM read
        ``prompt_tokens_details`` on a Responses object and silently
        got 0 cached tokens; this path reads the correct field.
        """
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
        """Record usage from an Anthropic Messages response.

        Anthropic's three input counters are **siblings**, not
        parent/child:

        * ``usage.input_tokens`` — fresh (base) input only.
        * ``usage.cache_creation_input_tokens`` — cache writes (1.25×
          base price, 5-minute TTL).  ``None`` when no writes
          happened.
        * ``usage.cache_read_input_tokens`` — cache reads (0.1× base
          price).  ``None`` when no reads happened.

        To align with the OpenAI-shaped ``prompt_tokens`` semantics
        (total input billed) we sum the three.  ``output_tokens``
        already folds thinking into the total billed output — the
        Messages API doesn't break it out and we don't try to
        estimate.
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
    #
    # The closures below capture ``model`` / ``tier`` / ``self`` so
    # each stream has its own private accumulator.  We record **once**
    # per stream — on the first chunk that carries usage info for
    # OpenAI (the SDK emits it exactly once at the end when the
    # caller set ``stream_options.include_usage``), and on
    # ``message_delta`` for Anthropic using cumulative counters (keep
    # the latest observation; a second, third, ... delta overwrites
    # earlier accumulator state so we always commit the final
    # numbers).

    def _install_openai_chat_stream_tap(
        self, response: StreamingChatResponse, model: str, tier: str,
    ) -> None:
        """Install a tap that records the single usage chunk (when any).

        OpenAI Chat streaming only emits usage when the caller opted
        in with ``stream_options.include_usage=True``.  Without
        opt-in, no chunk ever carries usage and the tap records
        nothing — matches the documented opt-in behaviour.
        """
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
        """Install a tap that records usage from ``response.completed`` events.

        The Responses API delivers final usage on the
        ``response.completed`` event (``event.response.usage``).  We
        gate on ``isinstance`` / attribute presence rather than
        stringly-typed event name matching so this survives SDK
        upgrades that add new event types.
        """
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
        """Install a tap that accumulates Anthropic streaming usage.

        Anthropic splits usage across two event types:

        * ``message_start`` carries the initial ``input_tokens`` and
          the cache counters in ``event.message.usage`` (known before
          any output tokens exist).
        * ``message_delta`` carries the **cumulative** output token
          count in ``event.usage.output_tokens`` plus (optionally)
          updated cache counters.

        The tap keeps the latest value of each field in a local
        accumulator and commits the final numbers when the generator
        drains.  Because the tap fires on every event but writes to
        the shared ``_stats`` only at stream end, we also track a
        ``message_stop`` signal to decide when to commit.  The
        ``RawMessageStopEvent`` has ``type="message_stop"`` and no
        payload — its arrival is the contract "no further
        usage/content chunks will arrive".
        """
        acc: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        committed = {"done": False}

        def _merge(usage: object) -> None:
            # ``MessageDeltaUsage`` and ``Usage`` both expose the same
            # field names; ``None`` fields mean "no change observed"
            # so we only overwrite when a non-None value appears.
            # Typed as ``object`` because the two SDK classes don't
            # share a protocol but do share field names — we just
            # introspect via ``getattr``.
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
        """Commit one response's usage to the shared stats under the lock.

        Tiny critical section — just integer increments — so a
        :class:`threading.Lock` is fine (matches V1 RouteLLM).  The
        lock exists to protect against multi-worker mode where the
        same interpreter can have concurrent request tasks; it is not
        cross-process.
        """
        with self._stats_lock:
            self._stats.record_usage(
                model, tier,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cache_creation_tokens=cache_creation_tokens,
            )
        log.debug(
            "RandomRoutingLLMBackend: recorded usage tier=%s model=%s "
            "prompt=%d completion=%d cached=%d cache_creation=%d",
            tier, model, prompt_tokens, completion_tokens,
            cached_tokens, cache_creation_tokens,
        )

    # ------------------------------------------------------------------
    # Public stats API (RoutingStatsProvider protocol + endpoint hook)
    # ------------------------------------------------------------------

    def get_routing_stats(self) -> dict[str, object]:
        """Return a snapshot of accumulated statistics + server config.

        Two sections: the counters built by
        :meth:`RoutingStats.to_dict` (documented in
        :mod:`nemo_switchyard.foundation.usage_cases.random_routing.random_routing_stats`),
        plus a ``_server_config`` block describing the immutable
        launch configuration (preset, per-tier model / backend_format
        / reasoning_effort / max_output_tokens / base_url, coin
        bias, package version).  The leading underscore mirrors
        ``_meta`` convention in the harness-written ``stats.json`` —
        metadata, not counters.

        ``_server_config`` is included even when ``enable_stats`` is
        off; it's the answer to "what was this server configured to
        do", which stays useful regardless of whether we're counting.
        """
        with self._stats_lock:
            snapshot = self._stats.to_dict()
        snapshot["_server_config"] = self._server_config_dict()
        return snapshot

    def _server_config_dict(self) -> dict[str, object]:
        """Structured snapshot of the immutable launch config.

        The single most useful review artifact from a benchmark run:
        answers "what backend_format / reasoning_effort / model was
        each tier running under" without the reviewer having to
        re-derive it from the CLI flags, the preset source, or the
        git commit.  A bug like routing Opus 4.7 via the OpenAI Chat
        Completions path (which LiteLLM translates to a shape
        Bedrock rejects) becomes visible at a glance.

        ``api_key`` is deliberately **not** emitted — callers don't
        need it for postmortem review and stats.json gets committed
        to the repo under ``reports/tb_runs/``.  ``has_api_key`` is
        a lossless-enough proxy for "was a key supplied explicitly vs
        resolved from env / SDK default".
        """
        def _tier(tier: RandomRoutingTier) -> dict[str, object]:
            tuning = tier.tuning
            # ``ReasoningEffort`` inherits ``str`` so ``.value`` round-
            # trips as a plain string; ``None`` stays ``None`` to
            # distinguish "passthrough" from any concrete level.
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

        # Package version — useful when the run is from a pip-
        # installed wheel and ``git_commit`` in the harness's
        # ``_meta`` isn't meaningful.  Import locally so module load
        # stays fast and a packaging-metadata import failure doesn't
        # take out the whole stats endpoint.
        try:
            from importlib.metadata import PackageNotFoundError, version
        except ImportError:
            switchyard_version = None
        else:
            try:
                switchyard_version = version("nemo-switchyard")
            except PackageNotFoundError:
                switchyard_version = None

        return {
            "preset": self._preset,
            "strong_probability": self._config.strong_probability,
            "enable_stats": self._config.enable_stats,
            "switchyard_version": switchyard_version,
            "strong": _tier(self._config.strong),
            "weak": _tier(self._config.weak),
        }

    def reset_routing_stats(self) -> None:
        """Reset all accumulated statistics to zero.

        No-op when ``config.enable_stats`` is ``False``.  Replaces the
        internal :class:`RoutingStats` instance rather than mutating
        fields in place so any reader holding a stale reference
        continues to see consistent (possibly non-zero) numbers.
        """
        if not self._config.enable_stats:
            return
        with self._stats_lock:
            self._stats = RoutingStats(
                strong_model=self._config.strong.model,
                weak_model=self._config.weak.model,
            )
        log.info("RandomRoutingLLMBackend: stats reset")

    def get_endpoint(self) -> NemoSwitchyardEndpoint | None:
        """Contribute the ``/v1/routing/stats`` HTTP endpoint.

        :class:`NemoSwitchyardServer` iterates
        :meth:`SwitchyardV2.iter_components` during app setup and
        calls ``component.get_endpoint()`` on every component that
        defines it.  Returning ``RoutingStatsEndpoint(self)`` wires
        ``GET /v1/routing/stats`` + ``POST /v1/routing/stats/reset``
        with zero caller boilerplate.

        Returns ``None`` when ``config.enable_stats`` is ``False`` —
        the endpoint (and its route) is suppressed entirely so a
        health-probe-only server surface stays clean.
        """
        if not self._config.enable_stats:
            return None
        from nemo_switchyard.server.endpoints.routing_stats_endpoint import (
            RoutingStatsEndpoint,
        )
        return RoutingStatsEndpoint(self)
