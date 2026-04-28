"""Multi-tier ``LLMBackend`` base class — dispatch one tier per request.

Accepts an arbitrary number of tiers — each tier is a (backend, model)
pair. Subclasses supply only the *picking strategy* via :meth:`_pick_tier`;
everything else — request-model mutation, ctx stamping, streaming usage
taps — is inherited.

Inbound format translation stays in the inner backends — each tier's
backend (e.g. :class:`OpenAILLMBackend`, :class:`AnthropicNativeLLMBackend`)
runs its own :meth:`ChatRequestTranslationEngine.to_any_of` at the top
of its ``call()``, so the multi-backend itself is format-agnostic and
just delegates ``(ctx, request)`` once a tier is chosen.

Stats and HTTP endpoint wiring are left to subclasses to implement as
they see fit (e.g., random routing with RoutingStats, or a future
RouteLLM backend with different observability).
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import TYPE_CHECKING

from nemo_switchyard.foundation.chat_request.base import ChatRequestType
from nemo_switchyard.foundation.infra.roles import LLMBackend

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.foundation.chat_request.base import ChatRequest
    from nemo_switchyard.foundation.chat_response.base import ChatResponse

log = logging.getLogger(__name__)


class MultiLLMBackend(LLMBackend):
    """N-tier LLM backend base — dispatch to one tier per request.

    Subclasses provide:

    * Inner backends + model names per tier via :meth:`_build_tiers`.
    * :meth:`_pick_tier` — return a tier label (arbitrary string).

    Optional overrides:
    * :meth:`get_endpoint` — contribute HTTP endpoints for stats / control.
    """

    def __init__(
        self,
        *,
        tiers: dict[str, tuple[LLMBackend, str]],
    ) -> None:
        """Initialize with a dict of tier_label -> (backend, model).

        Args:
            tiers: Dict mapping tier label (e.g. "strong", "weak") to a
                tuple of (backend, model_name).
        """
        self._backends: dict[str, LLMBackend] = {}
        self._models: dict[str, str] = {}
        for label, (backend, model) in tiers.items():
            self._backends[label] = backend
            self._models[label] = model

    # ------------------------------------------------------------------
    # LLMBackend protocol
    # ------------------------------------------------------------------

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        """Accept any inbound format — inner backends normalise."""
        return list(ChatRequestType)

    async def call(
        self, ctx: ProxyContext, request: ChatRequest,
    ) -> ChatResponse:
        tier_label = self._pick_tier(ctx, request)
        if tier_label not in self._backends:
            raise ValueError(
                f"_pick_tier returned {tier_label!r}; expected one of "
                f"{sorted(self._backends)}",
            )
        backend = self._backends[tier_label]
        model = self._models[tier_label]

        # Every ``ChatRequest`` subclass exposes ``body`` via its
        # provider ``TypedDict``; the abstract base doesn't declare it,
        # hence the ignore.
        request.body["model"] = model  # type: ignore[attr-defined]

        ctx.metadata["_routing_tier"] = tier_label
        ctx.metadata["_proxy_actual_model"] = model

        log.debug(
            "MultiLLMBackend(%s): picked tier=%s model=%s",
            type(self).__name__, tier_label, model,
        )

        response = await backend.call(ctx, request)
        self._on_response(ctx, response, tier_label, model)

        return response

    # ------------------------------------------------------------------
    # Subclass extension points
    # ------------------------------------------------------------------

    @abstractmethod
    def _pick_tier(self, ctx: ProxyContext, request: ChatRequest) -> str:
        """Return a tier label for this request (e.g. 'strong', 'weak')."""

    def _on_response(
        self, ctx: ProxyContext, response: ChatResponse, tier: str, model: str,
    ) -> None:
        """Hook for subclass-specific response handling (stats, logging, etc).

        Called after the backend returns but before returning to the caller.
        Default does nothing; override to add stats recording, taps, etc.
        """

