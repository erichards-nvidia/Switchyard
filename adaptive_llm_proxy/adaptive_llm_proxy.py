"""Main AdaptiveLLMProxy class - entry point for the library."""

from typing import Any, Optional

from .adaptive_llm_proxy_config import AdaptiveLLMProxyConfig
from .adaptive_llm_proxy_strategy_enum import AdaptiveLLMProxyStrategyEnum
from .adaptive_llm_proxy_exceptions import AdaptiveLLMProxyStrategyNotFoundError
from .strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from .strategy.adaptive_llm_proxy_routellm_strategy import AdaptiveLLMProxyRouteLLMStrategy
from .strategy.adaptive_llm_proxy_litellm_strategy import AdaptiveLLMProxyLiteLLMStrategy
from .strategy.adaptive_llm_proxy_stats_strategy import AdaptiveLLMProxyStatsStrategy
from .strategy.adaptive_llm_proxy_anthropic_to_openai_strategy import AdaptiveLLMProxyAnthropicToOpenAIStrategy
from .strategy.adaptive_llm_proxy_openai_to_anthropic_strategy import AdaptiveLLMProxyOpenAIToAnthropicStrategy


class AdaptiveLLMProxy:
    """
    Main entry point for the AdaptiveLLMProxy library.
    
    AdaptiveLLMProxy acts as a drop-in replacement for LiteLLM, routing requests
    through a chain of strategies before making the actual LLM call.
    
    Example usage:
    
    ```python
    from adaptive_llm_proxy import AdaptiveLLMProxy, AdaptiveLLMProxyConfig
    
    config = AdaptiveLLMProxyConfig.from_yaml("config.yaml")
    proxy = AdaptiveLLMProxy(config)
    
    # Sync usage
    response = proxy.completion(messages=[{"role": "user", "content": "Hello"}])
    
    # Async usage
    response = await proxy.acompletion(messages=[{"role": "user", "content": "Hello"}])
    ```
    """
    
    # Registry mapping strategy enums to their implementation classes
    STRATEGY_REGISTRY: dict[AdaptiveLLMProxyStrategyEnum, type[AdaptiveLLMProxyStrategy]] = {
        AdaptiveLLMProxyStrategyEnum.ROUTELLM: AdaptiveLLMProxyRouteLLMStrategy,
        AdaptiveLLMProxyStrategyEnum.LITELLM: AdaptiveLLMProxyLiteLLMStrategy,
        AdaptiveLLMProxyStrategyEnum.STATS: AdaptiveLLMProxyStatsStrategy,
        AdaptiveLLMProxyStrategyEnum.ANTHROPIC_TO_OPENAI: AdaptiveLLMProxyAnthropicToOpenAIStrategy,
        AdaptiveLLMProxyStrategyEnum.OPENAI_TO_ANTHROPIC: AdaptiveLLMProxyOpenAIToAnthropicStrategy,
    }
    
    def __init__(self, config: AdaptiveLLMProxyConfig) -> None:
        """
        Initialize AdaptiveLLMProxy with the given configuration.
        
        Args:
            config: The proxy configuration specifying strategies and their configs.
            
        Raises:
            AdaptiveLLMProxyStrategyNotFoundError: If a requested strategy is not registered.
        """
        self.config = config
        self.strategies: list[AdaptiveLLMProxyStrategy] = []
        
        # Instantiate strategies from config
        for strategy_enum in config.strategies:
            if strategy_enum not in self.STRATEGY_REGISTRY:
                raise AdaptiveLLMProxyStrategyNotFoundError(
                    f"Strategy '{strategy_enum.value}' is not registered. "
                    f"Available strategies: {list(self.STRATEGY_REGISTRY.keys())}"
                )
            
            strategy_class = self.STRATEGY_REGISTRY[strategy_enum]
            strategy_config = config.strategy_configs.get(strategy_enum)
            
            # Instantiate strategy with or without config
            if strategy_config is not None:
                strategy = strategy_class(strategy_config)
            else:
                strategy = strategy_class()
            
            self.strategies.append(strategy)
        
        # Map strategy enums to their instances for easy access
        self._strategy_map: dict[AdaptiveLLMProxyStrategyEnum, AdaptiveLLMProxyStrategy] = {
            enum: strategy 
            for enum, strategy in zip(config.strategies, self.strategies)
        }
    
    def get_strategy(self, strategy_enum: AdaptiveLLMProxyStrategyEnum) -> Optional[AdaptiveLLMProxyStrategy]:
        """
        Get a strategy instance by its enum.
        
        Args:
            strategy_enum: The strategy enum to look up.
            
        Returns:
            The strategy instance, or None if not found.
        """
        return self._strategy_map.get(strategy_enum)
    
    def completion(self, **kwargs: Any) -> Any:
        """
        Sync: Process a completion request through the strategy chain.
        
        This is a drop-in replacement for litellm.completion().
        
        Args:
            **kwargs: Request parameters in OpenAI format (messages, model, etc.).
            
        Returns:
            The completion response from the LLM.
        """
        current_kwargs = kwargs
        
        for i, strategy in enumerate(self.strategies):
            # Check if we're passing a response to a post-processing strategy
            if not isinstance(current_kwargs, dict):
                # Previous strategy returned a response object
                # Pass it to the next strategy via _response key
                result = strategy.process(_response=current_kwargs)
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
        current_kwargs = kwargs
        
        for i, strategy in enumerate(self.strategies):
            # Check if we're passing a response to a post-processing strategy
            if not isinstance(current_kwargs, dict):
                # Previous strategy returned a response object
                # Pass it to the next strategy via _response key
                result = await strategy.aprocess(_response=current_kwargs)
            else:
                result = await strategy.aprocess(**current_kwargs)
            
            if i == len(self.strategies) - 1:
                # Last strategy returns the final response
                return result
            
            # Result could be dict (modified kwargs) or response object
            current_kwargs = result
        
        # If no strategies, return kwargs as-is (shouldn't happen in practice)
        return current_kwargs
