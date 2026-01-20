"""LiteLLM strategy for unified LLM provider access."""

from typing import Any, Optional

import litellm

from .nemo_llm_proxy_strategy import NemoLLMProxyStrategy
from ..nemo_llm_proxy_litellm_strategy_config import NemoLLMProxyLiteLLMStrategyConfig


class NemoLLMProxyLiteLLMStrategy(NemoLLMProxyStrategy):
    """
    Strategy that uses LiteLLM for unified LLM provider access.
    
    LiteLLM provides a unified interface to 100+ LLM providers including
    OpenAI, Anthropic, Azure, Cohere, Hugging Face, and many more.
    
    This strategy is typically used as the final strategy in the chain
    to make the actual LLM API call.
    
    Example:
    
    ```python
    config = NemoLLMProxyLiteLLMStrategyConfig(
        model="gpt-4",
        timeout=30.0,
        max_retries=3,
    )
    strategy = NemoLLMProxyLiteLLMStrategy(config)
    
    response = strategy.process(
        messages=[{"role": "user", "content": "Hello"}],
        model="gpt-4",
    )
    ```
    """
    
    def __init__(
        self,
        config: Optional[NemoLLMProxyLiteLLMStrategyConfig] = None,
    ) -> None:
        """
        Initialize the LiteLLM strategy.
        
        Args:
            config: Strategy configuration. If None, uses default values.
        """
        if config is None:
            config = NemoLLMProxyLiteLLMStrategyConfig()
        
        self.config = config
        
        # Configure LiteLLM global settings
        if config.drop_params:
            litellm.drop_params = True
        
        # Set API key if provided
        if config.api_key:
            litellm.api_key = config.api_key
        
        # Set API base if provided
        if config.api_base:
            litellm.api_base = config.api_base
    
    def process(self, **kwargs: Any) -> Any:
        """
        Sync: Complete the request using LiteLLM.
        
        Args:
            **kwargs: Request parameters in OpenAI format.
                Required: messages (list of message dicts)
                Optional: model, temperature, max_tokens, etc.
            
        Returns:
            The completion response from LiteLLM.
        """
        # Use config model as default if not specified in kwargs
        if "model" not in kwargs and self.config.model:
            kwargs["model"] = self.config.model
        
        # Apply config settings
        if self.config.timeout and "timeout" not in kwargs:
            kwargs["timeout"] = self.config.timeout
        
        if self.config.max_retries and "num_retries" not in kwargs:
            kwargs["num_retries"] = self.config.max_retries
        
        if self.config.metadata:
            kwargs.setdefault("metadata", {}).update(self.config.metadata)
        
        # Call LiteLLM completion
        response = litellm.completion(**kwargs)
        
        return response
    
    async def aprocess(self, **kwargs: Any) -> Any:
        """
        Async: Complete the request using LiteLLM.
        
        Args:
            **kwargs: Request parameters in OpenAI format.
                Required: messages (list of message dicts)
                Optional: model, temperature, max_tokens, etc.
            
        Returns:
            The completion response from LiteLLM.
        """
        # Use config model as default if not specified in kwargs
        if "model" not in kwargs and self.config.model:
            kwargs["model"] = self.config.model
        
        # Apply config settings
        if self.config.timeout and "timeout" not in kwargs:
            kwargs["timeout"] = self.config.timeout
        
        if self.config.max_retries and "num_retries" not in kwargs:
            kwargs["num_retries"] = self.config.max_retries
        
        if self.config.metadata:
            kwargs.setdefault("metadata", {}).update(self.config.metadata)
        
        # Call LiteLLM async completion
        response = await litellm.acompletion(**kwargs)
        
        return response
