"""Abstract base class for NemoSwitchyard strategies."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint


class NemoSwitchyardStrategy(ABC):
    """
    Abstract base class for all proxy strategies.

    Strategies are chained together in a linear pipeline. Each strategy
    receives a ProxyContext and data, processes it, and returns the result
    to pass to the next strategy.

    The data can be anything - request kwargs dict, response object, etc.
    Strategies handle whatever they receive and return whatever makes sense.

    The ProxyContext provides shared state across the chain via ctx.metadata.

    All strategies must implement both sync and async versions.

    Strategies can optionally contribute an endpoint module to the server
    by overriding get_endpoint().

    Strategies that make LLM calls receive their client(s) via their
    constructor — there is no shared pool or service locator.
    """

    @abstractmethod
    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Sync: Process the data.

        Args:
            ctx: The shared proxy context for this request.
            data: The data from the previous strategy (kwargs dict or response).

        Returns:
            Any: Result to pass to the next strategy.
        """
        pass

    @abstractmethod
    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Async: Process the data.

        Args:
            ctx: The shared proxy context for this request.
            data: The data from the previous strategy (kwargs dict or response).

        Returns:
            Any: Result to pass to the next strategy.
        """
        pass

    async def aprocess_responses(self, ctx: "ProxyContext", data: Any) -> Any:
        """Async: Process a Responses API request.

        The default implementation delegates to ``aprocess`` so that
        strategies which don't care about the Responses API work
        transparently.  Override this in strategies that need to call
        ``litellm.aresponses()`` instead of ``litellm.acompletion()``.
        """
        return await self.aprocess(ctx, data)

    def list_models(self) -> Any:
        """
        Return model information from this strategy's backend.

        Override in strategies that have access to a model backend (e.g., OpenAI
        client). The default returns None, meaning this strategy cannot provide
        model information.

        Returns:
            Model listing response, or None if not supported.
        """
        return None

    async def alist_models(self) -> Any:
        """
        Async: Return model information from this strategy's backend.

        Override in strategies that have access to a model backend (e.g., OpenAI
        client). The default returns None, meaning this strategy cannot provide
        model information.

        Returns:
            Model listing response, or None if not supported.
        """
        return None

    async def aroute_only(self, ctx: "ProxyContext", data: Any) -> dict[str, Any] | None:
        """Return a routing decision without calling the LLM backend.

        Override in routing strategies to run the classifier and return
        a dict describing the routing outcome.  The default returns
        ``None``, meaning this strategy does not perform routing.

        Returns:
            A dict with at least ``routed_model`` and ``tier`` keys,
            or ``None`` if this strategy has no routing logic.
        """
        return None

    def get_client_info(self) -> list[dict[str, Any]] | None:
        """Return information about LLM clients used by this strategy.

        Override in strategies that own LLM client instances. Each entry
        describes one client with at least ``type`` and ``base_url`` keys.

        Returns:
            List of client-info dicts, or None if this strategy has no clients.
        """
        return None

    def is_ready(self) -> bool:
        """Return whether this strategy is ready to handle requests.

        Override in strategies that require initialization before they can
        serve traffic (e.g. loading a router model, connecting to a backend).
        The default returns ``True`` — strategies that are always ready after
        ``__init__`` do not need to override this.

        Called by the ``/ready`` endpoint to determine overall readiness.
        """
        return True

    def get_endpoint(self) -> "NemoSwitchyardEndpoint | None":
        """
        Optionally return an endpoint module contributed by this strategy.

        Override this method in a strategy subclass to automatically register
        additional HTTP routes when this strategy is active. For example, a
        stats strategy could expose a /stats endpoint.

        Returns:
            An endpoint module instance, or None if this strategy does not
            contribute any endpoints.
        """
        return None
