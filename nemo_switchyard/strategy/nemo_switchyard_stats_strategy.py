"""Stats tracking strategy for monitoring token usage."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy
from nemo_switchyard.config.nemo_switchyard_stats_strategy_config import NemoSwitchyardStatsStrategyConfig

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext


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


class NemoSwitchyardStatsStrategy(NemoSwitchyardStrategy):
    """
    Strategy that tracks and accumulates token usage statistics.
    
    This strategy should be placed AFTER the LLM strategy (OpenAIClient/RouteLLM)
    in the chain. It uses ctx.response to get the response and extract stats.
    
    Example:
    
    ```python
    strategies = [
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardStatsStrategy(NemoSwitchyardStatsStrategyConfig(
            log_per_request=True,
        )),
    ]
    
    proxy = NemoSwitchyard(strategies)
    response = proxy.completion(messages=[...])
    ```
    """
    
    def __init__(
        self,
        config: Optional[NemoSwitchyardStatsStrategyConfig] = None,
    ) -> None:
        """
        Initialize the Stats strategy.
        
        Args:
            config: Strategy configuration. If None, uses default values.
        """
        if config is None:
            config = NemoSwitchyardStatsStrategyConfig()
        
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
    
    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Process the response and record stats.
        
        Args:
            ctx: The shared proxy context.
            data: The response object.
            
        Returns:
            The data unchanged.
        """
        # Extract and record stats
        request_stats = self._extract_usage(data)
        self._record_stats(request_stats)
        self._log_request(request_stats)
        
        return data
    
    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Process the response and record stats."""
        return self.process(ctx, data)
    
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
