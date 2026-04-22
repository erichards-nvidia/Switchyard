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
the picked model, then delegates ``(ctx, request)`` to the picked
tier's inner backend unchanged.

See ``docs/random_routing_v2_design.md`` for the full design.
"""

from __future__ import annotations

import logging
import random
from typing import TYPE_CHECKING

from nemo_switchyard.foundation.chat_request.base import ChatRequestType
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_config import (
    BackendFormat,
    RandomRoutingConfig,
    RandomRoutingTier,
)

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.foundation.chat_request.base import ChatRequest
    from nemo_switchyard.foundation.chat_response.base import ChatResponse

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

    4. Delegate ``(ctx, request)`` to the picked tier's inner backend
       unchanged.  The inner backend runs its own
       :meth:`ChatRequestTranslationEngine.to_any_of` normalisation at
       the top of its ``call()``, so inbound format translation stays
       where it belongs.

    :attr:`supported_request_types` returns every known
    :class:`ChatRequestType` value — the router itself is
    format-agnostic; normalisation is the inner tier's problem.

    Args:
        config: The full routing configuration (both tiers + coin
            bias).  All validation — ``strong_probability`` range,
            non-empty ``model`` — happens on the config's
            ``__post_init__`` so misconfigurations fail at config
            construction rather than at backend construction.
        rng: Optional pre-seeded :class:`random.Random` for
            deterministic tests.  When ``None``, a fresh per-instance
            :class:`random.Random` is constructed so tests don't
            collide on the module-level RNG.
    """

    def __init__(
        self,
        config: RandomRoutingConfig,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self._config = config
        self._strong_backend = self._build_backend(config.strong)
        self._weak_backend = self._build_backend(config.weak)
        self._rng = rng if rng is not None else random.Random()
        log.info(
            "RandomRoutingLLMBackend: strong=%s[%s], weak=%s[%s], p_strong=%.3f",
            config.strong.model, config.strong.backend_format.value,
            config.weak.model, config.weak.backend_format.value,
            config.strong_probability,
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
            from nemo_switchyard.foundation.infra.openai_llm_backend import (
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

            from nemo_switchyard.foundation.infra.anthropic_native_llm_backend import (
                AnthropicNativeLLMBackend,
            )
            from nemo_switchyard.foundation.server.anthropic_probe import (
                strip_v1_suffix,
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
        self, ctx: "ProxyContext", request: "ChatRequest",
    ) -> "ChatResponse":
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
        # ``launch_claude.py``.
        request.body["model"] = tier.model  # type: ignore[attr-defined]

        ctx.metadata["_random_routing_tier"] = tier_label
        ctx.metadata["_proxy_actual_model"] = tier.model

        log.debug(
            "RandomRoutingLLMBackend: picked tier=%s model=%s format=%s",
            tier_label, tier.model, tier.backend_format.value,
        )
        return await backend.call(ctx, request)
