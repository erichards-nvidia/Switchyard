"""RouteLLM strategy for intelligent model routing."""

import os
from typing import Any, Optional

from .nemo_llm_proxy_strategy import NemoLLMProxyStrategy
from ..nemo_llm_proxy_routellm_strategy_config import NemoLLMProxyRouteLLMStrategyConfig
from ..nemo_llm_proxy_exceptions import NemoLLMProxyStrategyError


class NemoLLMProxyRouteLLMStrategy(NemoLLMProxyStrategy):
    """
    Strategy that uses RouteLLM for intelligent model routing.
    
    This strategy analyzes incoming queries and routes them to either a
    strong (expensive) model or a weak (cheap) model based on query complexity.
    
    RouteLLM's Controller handles both the routing decision AND the actual
    LLM API call, so this strategy is typically used as the final strategy
    in the chain.
    
    Example:
    
    ```python
    config = NemoLLMProxyRouteLLMStrategyConfig(
        router_type="mf",
        strong_model="gpt-4",
        weak_model="gpt-3.5-turbo",
        threshold=0.5,
    )
    strategy = NemoLLMProxyRouteLLMStrategy(config)
    
    response = strategy.process(messages=[{"role": "user", "content": "Hello"}])
    ```
    """
    
    def __init__(
        self,
        config: Optional[NemoLLMProxyRouteLLMStrategyConfig] = None,
    ) -> None:
        """
        Initialize the RouteLLM strategy.
        
        Args:
            config: Strategy configuration. If None, uses default values.
            
        Raises:
            NemoLLMProxyStrategyError: If API key is not available.
        """
        if config is None:
            config = NemoLLMProxyRouteLLMStrategyConfig()
        
        # Get API key from config or environment
        api_key = config.api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise NemoLLMProxyStrategyError(
                "API key is required for RouteLLM strategy. "
                "Set it via config.api_key or OPENAI_API_KEY environment variable."
            )
        
        # Import RouteLLM lazily to avoid import-time side effects
        from routellm.controller import Controller
        
        self.config = config
        self.router_type = config.router_type
        self.threshold = config.threshold
        
        # Build Controller kwargs
        controller_kwargs = {
            "routers": [config.router_type],
            "strong_model": config.strong_model,
            "weak_model": config.weak_model,
            "api_key": api_key,
        }
        
        # Add custom API base if specified
        if config.api_base:
            controller_kwargs["base_url"] = config.api_base
        
        # Initialize the RouteLLM Controller
        self.controller = Controller(**controller_kwargs)
    
    def process(self, **kwargs: Any) -> Any:
        """
        Sync: Route and complete the request using RouteLLM.
        
        Args:
            **kwargs: Request parameters in OpenAI format.
            
        Returns:
            The completion response from the routed model.
        """
        # Construct the model string for RouteLLM routing
        model = f"router-{self.router_type}-{self.threshold}"
        
        # RouteLLM Controller handles routing + completion
        response = self.controller.chat.completions.create(
            model=model,
            **kwargs,
        )
        
        return response
    
    async def aprocess(self, **kwargs: Any) -> Any:
        """
        Async: Route and complete the request using RouteLLM.
        
        Args:
            **kwargs: Request parameters in OpenAI format.
            
        Returns:
            The completion response from the routed model.
        """
        # Construct the model string for RouteLLM routing
        model = f"router-{self.router_type}-{self.threshold}"
        
        # RouteLLM Controller handles routing + completion
        # Note: RouteLLM's async API
        response = await self.controller.chat.completions.acreate(
            model=model,
            **kwargs,
        )
        
        return response
