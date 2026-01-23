"""Stats tracking strategy for monitoring token usage."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_stats_strategy_config import AdaptiveLLMProxyStatsStrategyConfig


@dataclass
class RequestStats:
    """Stats for a single request."""
    
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: Optional[str] = None
    timestamp: Optional[datetime] = None


@dataclass
class AccumulatedStats:
    """Accumulated stats across multiple requests."""
    
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_requests: int = 0
    requests_by_model: dict[str, int] = field(default_factory=dict)
    tokens_by_model: dict[str, dict[str, int]] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_requests": self.total_requests,
            "requests_by_model": self.requests_by_model.copy(),
            "tokens_by_model": {k: v.copy() for k, v in self.tokens_by_model.items()},
        }


class AdaptiveLLMProxyStatsStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that tracks and accumulates token usage statistics.
    
    This strategy should be placed AFTER the LLM strategy (LiteLLM/RouteLLM)
    in the chain. It receives the response, extracts token usage, accumulates
    stats, and returns the response unchanged.
    
    Example:
    
    ```python
    config = AdaptiveLLMProxyConfig(
        strategies=[
            AdaptiveLLMProxyStrategyEnum.LITELLM,
            AdaptiveLLMProxyStrategyEnum.STATS,  # After LLM strategy
        ],
        strategy_configs={
            AdaptiveLLMProxyStrategyEnum.STATS: AdaptiveLLMProxyStatsStrategyConfig(
                log_per_request=True,
            ),
        }
    )
    
    proxy = AdaptiveLLMProxy(config)
    response = proxy.completion(messages=[...])
    
    # Get accumulated stats
    stats_strategy = proxy.get_strategy(AdaptiveLLMProxyStrategyEnum.STATS)
    print(stats_strategy.get_stats())
    ```
    """
    
    def __init__(
        self,
        config: Optional[AdaptiveLLMProxyStatsStrategyConfig] = None,
    ) -> None:
        """
        Initialize the Stats strategy.
        
        Args:
            config: Strategy configuration. If None, uses default values.
        """
        if config is None:
            config = AdaptiveLLMProxyStatsStrategyConfig()
        
        self.config = config
        self._stats = AccumulatedStats()
    
    def _extract_usage(self, response: Any) -> RequestStats:
        """Extract token usage from a response object."""
        stats = RequestStats()
        
        # Try to get usage from response
        usage = getattr(response, "usage", None)
        if usage is not None:
            stats.prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            stats.completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            stats.total_tokens = getattr(usage, "total_tokens", 0) or 0
        
        # Get model info
        if self.config.include_model_info:
            stats.model = getattr(response, "model", None)
        
        # Add timestamp
        if self.config.include_timestamps:
            stats.timestamp = datetime.now()
        
        return stats
    
    def _record_stats(self, request_stats: RequestStats) -> None:
        """Record stats from a request into accumulated stats."""
        self._stats.total_prompt_tokens += request_stats.prompt_tokens
        self._stats.total_completion_tokens += request_stats.completion_tokens
        self._stats.total_tokens += request_stats.total_tokens
        self._stats.total_requests += 1
        
        # Track per-model stats
        if request_stats.model:
            model = request_stats.model
            
            # Request count by model
            self._stats.requests_by_model[model] = (
                self._stats.requests_by_model.get(model, 0) + 1
            )
            
            # Token count by model
            if model not in self._stats.tokens_by_model:
                self._stats.tokens_by_model[model] = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
            self._stats.tokens_by_model[model]["prompt_tokens"] += request_stats.prompt_tokens
            self._stats.tokens_by_model[model]["completion_tokens"] += request_stats.completion_tokens
            self._stats.tokens_by_model[model]["total_tokens"] += request_stats.total_tokens
    
    def _log_request(self, request_stats: RequestStats) -> None:
        """Log stats for a single request."""
        if not self.config.log_per_request:
            return
        
        model_info = f" [{request_stats.model}]" if request_stats.model else ""
        print(
            f"[Stats]{model_info} "
            f"prompt={request_stats.prompt_tokens}, "
            f"completion={request_stats.completion_tokens}, "
            f"total={request_stats.total_tokens}"
        )
    
    def process(self, **kwargs: Any) -> Any:
        """
        Sync: Process the response and record stats.
        
        This strategy expects to receive a response object from the previous
        strategy via the _response key.
        
        Args:
            **kwargs: Should contain '_response' key with the response object.
            
        Returns:
            The response object unchanged.
        """
        response = kwargs.get("_response")
        
        if response is None:
            # No response to process
            return kwargs
        
        # Extract and record stats
        request_stats = self._extract_usage(response)
        self._record_stats(request_stats)
        self._log_request(request_stats)
        
        return response
    
    async def aprocess(self, **kwargs: Any) -> Any:
        """
        Async: Process the response and record stats.
        
        Same as process() but for async context.
        
        Args:
            **kwargs: Should contain '_response' key with the response object.
            
        Returns:
            The response object unchanged.
        """
        # Same logic as sync - stats tracking doesn't need async
        return self.process(**kwargs)
    
    def get_stats(self) -> dict[str, Any]:
        """
        Get accumulated statistics.
        
        Returns:
            Dictionary with accumulated stats:
            - total_prompt_tokens: Total input tokens across all requests
            - total_completion_tokens: Total output tokens across all requests
            - total_tokens: Total tokens (input + output)
            - total_requests: Number of requests made
            - requests_by_model: Request count per model
            - tokens_by_model: Token breakdown per model
        """
        return self._stats.to_dict()
    
    def reset_stats(self) -> None:
        """Reset all accumulated statistics."""
        self._stats = AccumulatedStats()
    
    def get_average_tokens_per_request(self) -> dict[str, float]:
        """
        Get average token usage per request.
        
        Returns:
            Dictionary with average prompt, completion, and total tokens.
        """
        if self._stats.total_requests == 0:
            return {
                "avg_prompt_tokens": 0.0,
                "avg_completion_tokens": 0.0,
                "avg_total_tokens": 0.0,
            }
        
        return {
            "avg_prompt_tokens": self._stats.total_prompt_tokens / self._stats.total_requests,
            "avg_completion_tokens": self._stats.total_completion_tokens / self._stats.total_requests,
            "avg_total_tokens": self._stats.total_tokens / self._stats.total_requests,
        }
