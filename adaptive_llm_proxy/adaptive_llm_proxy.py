"""Main AdaptiveLLMProxy class - entry point for the library."""

from typing import Any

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
        original_kwargs = kwargs.copy()
        current_kwargs = kwargs

        for i, strategy in enumerate(self.strategies):
            # Check if we're passing a response to a post-processing strategy
            if not isinstance(current_kwargs, dict):
                # Previous strategy returned a response object
                # Pass it to the next strategy via _response key along with original request
                result = strategy.process(_response=current_kwargs, _request_kwargs=original_kwargs)
            else:
                result = strategy.process(**current_kwargs)

            if i == len(self.strategies) - 1:
                # Last strategy returns the final response
                return result

            # Result could be dict (modified kwargs) or response object
            current_kwargs = result

        # If no strategies, return kwargs as-is (shouldn't happen in practice)
        return current_kwargs
    
    async def acompletion(self, **kwargs: Any) -> Any:
        """
        Async: Process a completion request through the strategy chain.

        This is a drop-in replacement for litellm.acompletion().

        Args:
            **kwargs: Request parameters in OpenAI format (messages, model, etc.).

        Returns:
            The completion response from the LLM.
        """
        original_kwargs = kwargs.copy()
        current_kwargs = kwargs

        for i, strategy in enumerate(self.strategies):
            # Check if we're passing a response to a post-processing strategy
            if not isinstance(current_kwargs, dict):
                # Previous strategy returned a response object
                # Pass it to the next strategy via _response key along with original request
                result = await strategy.aprocess(_response=current_kwargs, _request_kwargs=original_kwargs)
            else:
                result = await strategy.aprocess(**current_kwargs)

            if i == len(self.strategies) - 1:
                # Last strategy returns the final response
                return result

            # Result could be dict (modified kwargs) or response object
            current_kwargs = result

        # If no strategies, return kwargs as-is (shouldn't happen in practice)
        return current_kwargs
