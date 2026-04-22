"""Abstract base class for router plugins.

A router plugin encapsulates a single concern: given a user prompt,
decide which model should handle the request.  The plugin does NOT
make the LLM call itself — that's handled by
:class:`NemoSwitchyardPluginRouterStrategy`, which wraps any plugin
and provides the full strategy interface (LiteLLM calls, context
trimming, stats tracking, etc.).

To create a new router plugin:

1. Subclass :class:`NemoSwitchyardRouterPlugin`.
2. Implement :meth:`route` (and optionally :meth:`aroute` for async).
3. Optionally implement :meth:`initialize` for setup (model loading, etc.).
4. Wrap it with :class:`NemoSwitchyardPluginRouterStrategy`.

Example::

    class MyRouter(NemoSwitchyardRouterPlugin):
        def route(self, prompt, messages, **kwargs):
            if "math" in prompt.lower():
                return RoutingDecision(model="gpt-4o", metadata={"reason": "math"})
            return RoutingDecision(model="gpt-4o-mini", metadata={"reason": "simple"})

    strategy = NemoSwitchyardPluginRouterStrategy(
        config=PluginRouterStrategyConfig(default_model="gpt-4o"),
        router=MyRouter(),
    )
"""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RoutingDecision:
    """The result of a routing decision.

    Attributes:
        model: The model name to route to (in LiteLLM format).
        metadata: Arbitrary metadata about the decision (logged, stored
            in ProxyContext, and included in stats).  Examples: matched
            signal name, confidence score, decision priority.
    """

    model: str
    metadata: dict[str, Any] = field(default_factory=dict)


class NemoSwitchyardRouterPlugin(ABC):
    """Abstract base class for pluggable routers.

    A router plugin is responsible for one thing: deciding which model
    should handle a given request.  It receives the user prompt (already
    extracted from the message list) and the full message history for
    context, and returns a :class:`RoutingDecision`.
    """

    @property
    def name(self) -> str:
        """Human-readable name for this router (used in logs/stats).

        Defaults to the class name.  Override for a friendlier label.
        """
        return self.__class__.__name__

    def initialize(self) -> None:  # noqa: B027
        """Optional setup hook called once before the first request.

        Use this for expensive one-time work: loading models, warming
        caches, establishing connections, etc.  Called by the wrapping
        strategy during ``__init__``.

        The default implementation is a no-op.
        """

    async def ainitialize(self) -> None:
        """Async version of :meth:`initialize`.

        Called instead of :meth:`initialize` when the wrapping strategy
        is used in an async context.  The default delegates to the sync
        version via ``asyncio.to_thread`` so that blocking I/O in
        :meth:`initialize` (model loading, file reads, etc.) does not
        block the event loop.

        Override this directly when your setup is natively async.
        """
        await asyncio.to_thread(self.initialize)

    @abstractmethod
    def route(
        self,
        prompt: str | None,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> RoutingDecision:
        """Decide which model should handle this request.

        Args:
            prompt: The extracted user prompt text (last user message).
                May be ``None`` when no user message is found (e.g.
                tool-call-only conversations).  Routers should fall
                back to a default model in this case.
            messages: The full message list from the request, for
                routers that need multi-turn context.
            **kwargs: Additional request parameters (model, temperature,
                etc.) for routers that factor them into decisions.

        Returns:
            A :class:`RoutingDecision` with the target model.
        """

    async def aroute(
        self,
        prompt: str | None,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> RoutingDecision:
        """Async version of :meth:`route`.

        Override this when your router needs to make async calls (HTTP
        APIs, async DB lookups, etc.).  The default delegates to the
        sync :meth:`route`.
        """
        return self.route(prompt, messages, **kwargs)

    def get_stats(self) -> dict[str, Any] | None:
        """Return router-specific statistics.

        Override to expose custom metrics (e.g. signal hit rates, cache
        stats, classifier latencies).  These are merged into the stats
        endpoint response under a ``"router"`` key.

        Returns ``None`` by default (no custom stats).
        """
        return None

    def reset_stats(self) -> None:  # noqa: B027
        """Reset router-specific statistics.

        Override alongside :meth:`get_stats` when your router tracks
        internal metrics.  The default is a no-op.
        """

    def shutdown(self) -> None:  # noqa: B027
        """Cleanup hook called when the strategy is being torn down.

        Close connections, release resources, etc.  Default is a no-op.
        """
