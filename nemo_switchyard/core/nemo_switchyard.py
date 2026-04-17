"""Main NemoSwitchyard class - entry point for the library."""

from typing import Any, ClassVar

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy


class NemoSwitchyard:
    """
    Main entry point for the NemoSwitchyard library.

    NemoSwitchyard routes requests through a chain of strategies
    before making the actual LLM call.

    Example usage:

    ```python
    from nemo_switchyard import NemoSwitchyard
    from nemo_switchyard.strategy import (
        NemoSwitchyardRouteLLMStrategy,
        NemoSwitchyardOpenAIClientStrategy,
    )

    strategies = [
        NemoSwitchyardRouteLLMStrategy(routellm_config),
        NemoSwitchyardOpenAIClientStrategy(openai_config),
    ]
    proxy = NemoSwitchyard(strategies)

    # Sync usage
    response = proxy.completion(messages=[{"role": "user", "content": "Hello"}])

    # Async usage
    response = await proxy.acompletion(messages=[{"role": "user", "content": "Hello"}])
    ```
    """

    strategies: list[NemoSwitchyardStrategy]

    #: Name of the attribute ``NemoSwitchyardServer`` stashes this instance
    #: onto via ``app.state``.  Endpoint handlers read it back as
    #: ``request.app.state.proxy``.
    state_key: ClassVar[str] = "proxy"

    def __init__(self, strategies: list[NemoSwitchyardStrategy]) -> None:
        """
        Initialize NemoSwitchyard with a list of strategies.

        Args:
            strategies: List of strategy instances to process requests through.
                Each strategy should be fully configured with its own LLM
                client(s) via its constructor.
        """
        self.strategies = strategies

    def iter_components(self) -> list[Any]:
        """Return the chain components for server-side shutdown and endpoint contribution.

        ``NemoSwitchyardServer`` iterates this list to:

        - call ``component.shutdown()`` during app teardown (if defined)
        - collect ``component.get_endpoint()`` contributions during setup
          (if defined)

        For V1 the components are simply the strategies.
        """
        return list(self.strategies)

    def completion(self, **kwargs: Any) -> Any:
        """
        Sync: Process a completion request through the strategy chain.

        Args:
            **kwargs: Request parameters in OpenAI format (messages, model, etc.).

        Returns:
            The completion response from the LLM.
        """
        ctx = ProxyContext()
        data: Any = kwargs

        for strategy in self.strategies:
            data = strategy.process(ctx, data)

        return data

    async def acompletion(self, **kwargs: Any) -> Any:
        """
        Async: Process a completion request through the strategy chain.

        Args:
            **kwargs: Request parameters in OpenAI format (messages, model, etc.).

        Returns:
            The completion response from the LLM.
        """
        ctx = ProxyContext()
        data: Any = kwargs

        for strategy in self.strategies:
            data = await strategy.aprocess(ctx, data)

        return data

    async def aresponses(self, **kwargs: Any) -> Any:
        """Async: Process a Responses API request through the strategy chain.

        Strategies that support the Responses API should implement
        ``aprocess_responses``.  This method mirrors ``acompletion``
        but calls ``aprocess_responses`` on each strategy.

        Args:
            **kwargs: Request parameters in OpenAI Responses API format.

        Returns:
            The Responses API response (or streaming iterator).
        """
        ctx = ProxyContext()
        data: Any = kwargs

        for strategy in self.strategies:
            data = await strategy.aprocess_responses(ctx, data)

        return data

    def list_models(self) -> Any:
        """
        Query strategies for available models.

        Iterates through strategies and returns the first non-None response.
        Unlike completion (which chains all strategies), model listing uses a
        first-responder pattern -- only one strategy needs to answer.

        Returns:
            Model listing response from the first capable strategy, or None.
        """
        for strategy in self.strategies:
            result = strategy.list_models()
            if result is not None:
                return result
        return None

    async def alist_models(self) -> Any:
        """
        Async: Query strategies for available models.

        Iterates through strategies and returns the first non-None response.
        Unlike completion (which chains all strategies), model listing uses a
        first-responder pattern -- only one strategy needs to answer.

        Returns:
            Model listing response from the first capable strategy, or None.
        """
        for strategy in self.strategies:
            result = await strategy.alist_models()
            if result is not None:
                return result
        return None
