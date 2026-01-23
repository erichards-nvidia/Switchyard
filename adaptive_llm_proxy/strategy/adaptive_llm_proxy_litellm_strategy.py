"""LiteLLM strategy for unified LLM provider access."""

from typing import Any, Awaitable, Callable

import litellm

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy


class AdaptiveLLMProxyLiteLLMStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that uses LiteLLM for unified LLM provider access.
    
    LiteLLM provides a unified interface to 100+ LLM providers including
    OpenAI, Anthropic, Azure, Cohere, Hugging Face, and many more.
    
    This strategy is typically used as the final strategy in the chain
    to make the actual LLM API call.
    
    Configuration is done the standard LiteLLM way via environment variables:
    - OPENAI_API_KEY for OpenAI
    - ANTHROPIC_API_KEY for Anthropic
    - etc.
    
    Example:
    
    ```python
    import os
    os.environ["OPENAI_API_KEY"] = "your-openai-key"
    
    strategy = AdaptiveLLMProxyLiteLLMStrategy()
    
    response = strategy.process(
        model="openai/gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
    )
    ```
    """
    
    def __init__(
        self,
        completion_fn: Callable[..., Any] | None = None,
        acompletion_fn: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        """
        Initialize the LiteLLM strategy.
        
        Args:
            completion_fn: Optional sync completion callable. Defaults to litellm.completion.
            acompletion_fn: Optional async completion callable. Defaults to litellm.acompletion.
        """
        self._completion = completion_fn or litellm.completion
        self._acompletion = acompletion_fn or litellm.acompletion
    
    def process(self, **kwargs: Any) -> Any:
        """
        Sync: Complete the request using LiteLLM.
        
        Args:
            **kwargs: Request parameters in OpenAI format.
                Required: model, messages (list of message dicts)
                Optional: temperature, max_tokens, etc.
            
        Returns:
            The completion response from LiteLLM.
        """
        return self._completion(**kwargs)
    
    async def aprocess(self, **kwargs: Any) -> Any:
        """
        Async: Complete the request using LiteLLM.
        
        Args:
            **kwargs: Request parameters in OpenAI format.
                Required: model, messages (list of message dicts)
                Optional: temperature, max_tokens, etc.
            
        Returns:
            The completion response from LiteLLM.
        """
        return await self._acompletion(**kwargs)
