"""NoOp (do nothing) strategy for demo and testing purposes."""

from typing import Any

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy


class AdaptiveLLMProxyNoOpStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that does nothing - passes through requests and responses unchanged.
    
    This strategy is useful for demo and testing purposes when you want to
    see the proxy working without any actual processing.
    
    Example:
    
    ```python
    strategy = AdaptiveLLMProxyNoOpStrategy()
    
    # Request passes through unchanged
    result = strategy.process(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
    )
    # result == {"model": "gpt-4", "messages": [...]}
    ```
    """

    def process(self, **kwargs: Any) -> dict[str, Any] | Any:
        """
        Sync: Pass through request/response unchanged.
        
        Args:
            **kwargs: The request parameters or response.
            
        Returns:
            The same kwargs unchanged, or the response if _response is present.
        """
        # If we received a response object, pass it through
        if "_response" in kwargs:
            return kwargs["_response"]
        # Otherwise pass through kwargs unchanged
        return kwargs

    async def aprocess(self, **kwargs: Any) -> dict[str, Any] | Any:
        """
        Async: Pass through request/response unchanged.
        
        Args:
            **kwargs: The request parameters or response.
            
        Returns:
            The same kwargs unchanged, or the response if _response is present.
        """
        # If we received a response object, pass it through
        if "_response" in kwargs:
            return kwargs["_response"]
        # Otherwise pass through kwargs unchanged
        return kwargs
