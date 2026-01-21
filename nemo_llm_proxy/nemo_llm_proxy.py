"""Main NemoLLMProxy class - entry point for the library."""

from typing import Any, Optional

from .nemo_llm_proxy_config import NemoLLMProxyConfig
from .nemo_llm_proxy_strategy_enum import NemoLLMProxyStrategyEnum
from .nemo_llm_proxy_exceptions import NemoLLMProxyStrategyNotFoundError
from .strategy.nemo_llm_proxy_strategy import NemoLLMProxyStrategy
from .strategy.nemo_llm_proxy_routellm_strategy import NemoLLMProxyRouteLLMStrategy
from .strategy.nemo_llm_proxy_litellm_strategy import NemoLLMProxyLiteLLMStrategy
from .strategy.nemo_llm_proxy_stats_strategy import NemoLLMProxyStatsStrategy
from .strategy.nemo_llm_proxy_anthropic_to_openai_strategy import NemoLLMProxyAnthropicToOpenAIStrategy
from .strategy.nemo_llm_proxy_openai_to_anthropic_strategy import NemoLLMProxyOpenAIToAnthropicStrategy


class NemoLLMProxy:
    """
    Main entry point for the NemoLLMProxy library.
    
    NemoLLMProxy acts as a drop-in replacement for LiteLLM, routing requests
    through a chain of strategies before making the actual LLM call.
    
    Example usage:
    
    ```python
    from nemo_llm_proxy import NemoLLMProxy, NemoLLMProxyConfig
    
    config = NemoLLMProxyConfig.from_yaml("config.yaml")
    proxy = NemoLLMProxy(config)
    
    # Sync usage
    response = proxy.completion(messages=[{"role": "user", "content": "Hello"}])
    
    # Async usage
    response = await proxy.acompletion(messages=[{"role": "user", "content": "Hello"}])
    ```
    """
    
    # Registry mapping strategy enums to their implementation classes
    STRATEGY_REGISTRY: dict[NemoLLMProxyStrategyEnum, type[NemoLLMProxyStrategy]] = {
        NemoLLMProxyStrategyEnum.ROUTELLM: NemoLLMProxyRouteLLMStrategy,
        NemoLLMProxyStrategyEnum.LITELLM: NemoLLMProxyLiteLLMStrategy,
        NemoLLMProxyStrategyEnum.STATS: NemoLLMProxyStatsStrategy,
        NemoLLMProxyStrategyEnum.ANTHROPIC_TO_OPENAI: NemoLLMProxyAnthropicToOpenAIStrategy,
        NemoLLMProxyStrategyEnum.OPENAI_TO_ANTHROPIC: NemoLLMProxyOpenAIToAnthropicStrategy,
    }
    
    def __init__(self, config: NemoLLMProxyConfig) -> None:
        """
        Initialize NemoLLMProxy with the given configuration.
        
        Args:
            config: The proxy configuration specifying strategies and their configs.
            
        Raises:
            NemoLLMProxyStrategyNotFoundError: If a requested strategy is not registered.
        """
        self.config = config
        self.strategies: list[NemoLLMProxyStrategy] = []
        
        # Instantiate strategies from config
        for strategy_enum in config.strategies:
            if strategy_enum not in self.STRATEGY_REGISTRY:
                raise NemoLLMProxyStrategyNotFoundError(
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
        self._strategy_map: dict[NemoLLMProxyStrategyEnum, NemoLLMProxyStrategy] = {
            enum: strategy 
            for enum, strategy in zip(config.strategies, self.strategies)
        }
    
    def get_strategy(self, strategy_enum: NemoLLMProxyStrategyEnum) -> Optional[NemoLLMProxyStrategy]:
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
