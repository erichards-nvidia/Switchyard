"""Main AdaptiveLLMProxy class - entry point for the library."""

from typing import Any

from adaptive_llm_proxy.proxy_context import ProxyContext
from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy


class AdaptiveLLMProxy:
    """
    Main entry point for the AdaptiveLLMProxy library.
    
    AdaptiveLLMProxy routes requests through a chain of strategies
    before making the actual LLM call.
    
    Example usage:
    
    ```python
    from adaptive_llm_proxy import AdaptiveLLMProxy
    from adaptive_llm_proxy.strategy import (
        AdaptiveLLMProxyRouteLLMStrategy,
        AdaptiveLLMProxyLiteLLMStrategy,
    )
    
    strategies = [
        AdaptiveLLMProxyRouteLLMStrategy(routellm_config),
        AdaptiveLLMProxyLiteLLMStrategy(),
    ]
    proxy = AdaptiveLLMProxy(strategies)
    
    # Sync usage
    response = proxy.completion(messages=[{"role": "user", "content": "Hello"}])
    
    # Async usage
    response = await proxy.acompletion(messages=[{"role": "user", "content": "Hello"}])
    ```
    """
    
    def __init__(self, strategies: list[AdaptiveLLMProxyStrategy]) -> None:
        """
        Initialize AdaptiveLLMProxy with a list of strategies.
        
        Args:
            strategies: List of strategy instances to process requests through.
        """
        self.strategies = strategies
    
    def completion(self, **kwargs: Any) -> Any:
        """
        Sync: Process a completion request through the strategy chain.

        This is a drop-in replacement for litellm.completion().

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

        This is a drop-in replacement for litellm.acompletion().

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
