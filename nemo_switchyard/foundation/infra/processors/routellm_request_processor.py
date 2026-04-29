"""RouteLLM request processor — classifier-driven tier selection.

Picks ``"strong"`` or ``"weak"`` based on a classifier score against a
threshold and stamps the result into ``ctx.metadata[CTX_ROUTELLM_TIER]``
for the downstream :class:`RouteLLMLLMBackend` to dispatch on. Mirrors
:class:`RandomRoutingIGWRequestProcessor`'s shape; the only difference
is the picking logic (classifier score vs. weighted coin).

Classifier weights are loaded once per process via
:class:`ResourceCache` so two processors configured with the same
``router_type`` + ``classifier_model`` share one in-memory copy. The
cache is refcounted: ``startup()`` acquires, ``shutdown()`` releases,
the model unloads when the last referent goes away.

The classifier object is duck-typed — anything exposing
``calculate_strong_win_rate(prompt: str) -> float`` works. In production
this is a ``routellm.controller.Controller``'s router; tests can pass a
fake.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

from nemo_switchyard.foundation.infra.backends.routellm_llm_backend import (
    CTX_ROUTELLM_TIER,
)
from nemo_switchyard.foundation.infra.resource_cache import ResourceCache
from nemo_switchyard.foundation.infra.roles import RequestProcessor

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.foundation.chat_request.base import ChatRequest
    from nemo_switchyard.foundation.infra.factories.routellm import RouteLLMConfig

log = logging.getLogger(__name__)

# Process-wide cache so multiple processors with the same classifier
# share one loaded copy. Refcounted; an entry evicts on the last release.
_classifier_cache: ResourceCache[Any] = ResourceCache()


class _ClassifierProtocol(Protocol):
    """Duck type for the routellm router objects we score with."""

    def calculate_strong_win_rate(self, prompt: str) -> float: ...


class RouteLLMRequestProcessor(RequestProcessor):
    """Score the request and pick a tier; stamp the choice into ``ctx.metadata``.

    Args:
        config: The full :class:`RouteLLMConfig` — both tiers, threshold,
            router type, classifier model.
        classifier: Pre-built classifier (Python escape hatch for
            tests / non-routellm classifiers). When supplied, the
            processor skips :class:`ResourceCache` entirely and uses
            this object directly. Production callers leave this
            ``None`` and let ``startup()`` load via the cache.
    """

    def __init__(
        self,
        config: RouteLLMConfig,
        *,
        classifier: _ClassifierProtocol | None = None,
    ) -> None:
        self._config = config
        self._cache_key = (
            f"routellm-classifier:{config.router_type}:{config.classifier_model}"
        )
        # When a pre-built classifier is injected, ResourceCache is
        # bypassed (tests + custom classifiers). The instance still
        # owns its reference and skips acquire/release on lifecycle.
        self._injected = classifier is not None
        self._classifier: _ClassifierProtocol | None = classifier

    async def startup(self) -> None:
        if self._injected:
            return
        self._classifier = await _classifier_cache.acquire(
            self._cache_key, self._load_classifier,
        )

    async def shutdown(self) -> None:
        if self._injected:
            return
        await _classifier_cache.release(self._cache_key, self._unload_classifier)
        self._classifier = None

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        if self._classifier is None:
            # Defensive — startup() should have run. Default to strong
            # so traffic still flows; log loud so the misuse is visible.
            log.warning(
                "RouteLLMRequestProcessor.process called before startup — "
                "defaulting to 'strong' tier",
            )
            ctx.metadata[CTX_ROUTELLM_TIER] = "strong"
            return request

        prompt = _extract_user_prompt(request)
        if prompt is None:
            log.info("RouteLLM: no user prompt extracted, defaulting to strong")
            ctx.metadata[CTX_ROUTELLM_TIER] = "strong"
            return request

        score = float(self._classifier.calculate_strong_win_rate(prompt))
        tier = "strong" if score >= self._config.threshold else "weak"
        ctx.metadata[CTX_ROUTELLM_TIER] = tier
        log.info(
            "RouteLLM: score=%.4f threshold=%.4f -> %s",
            score, self._config.threshold, tier,
        )
        return request

    # ------------------------------------------------------------------
    # Classifier load / unload — overridable for non-routellm classifiers.
    # ------------------------------------------------------------------

    async def _load_classifier(self) -> _ClassifierProtocol:
        # Local import keeps the routellm[serve] dependency optional —
        # only paid for when this processor's startup actually runs.
        from routellm.controller import Controller  # type: ignore[import-untyped]

        controller = Controller(
            routers=[self._config.router_type],
            strong_model=self._config.strong.model,
            weak_model=self._config.weak.model,
        )
        return controller.routers[self._config.router_type]  # type: ignore[no-any-return]

    async def _unload_classifier(self, value: _ClassifierProtocol) -> None:  # noqa: ARG002
        # routellm classifiers don't expose a teardown; rely on Python
        # GC + the refcount to evict from the cache. If a future
        # classifier needs explicit unloading, override this method.
        return None


def _extract_user_prompt(request: ChatRequest) -> str | None:
    """Best-effort extraction of the latest user-turn text from a request.

    Returns ``None`` when no user text is found — the processor falls
    back to the strong tier in that case (matches V1 behaviour).

    Handles three inbound shapes:

    * OpenAI Chat / Anthropic — ``body["messages"]`` list of dicts.
    * Responses API — ``body["input"]`` either a plain string or a
      list of typed input items.
    """
    body = getattr(request, "body", None)
    if not isinstance(body, dict):
        return None

    messages = body.get("messages")
    if isinstance(messages, list):
        prompt = _last_user_text_from_messages(messages)
        if prompt:
            return prompt

    raw_input = body.get("input")
    if isinstance(raw_input, str) and raw_input:
        return raw_input
    if isinstance(raw_input, list):
        prompt = _last_user_text_from_messages(raw_input)
        if prompt:
            return prompt

    return None


def _last_user_text_from_messages(messages: list[Any]) -> str | None:
    """Return the concatenated text of the last user-role message, or None."""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content if content else None
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            if parts:
                return "\n".join(parts)
    return None
