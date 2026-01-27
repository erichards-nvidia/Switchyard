"""Debug strategy for printing request/response data to terminal."""

import json
import logging
from typing import TYPE_CHECKING, Any, Optional

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_debug_strategy_config import AdaptiveLLMProxyDebugStrategyConfig

if TYPE_CHECKING:
    from adaptive_llm_proxy.proxy_context import ProxyContext


logger = logging.getLogger(__name__)


class AdaptiveLLMProxyDebugStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that prints request/response data to the terminal for debugging.

    This strategy prints the current state and passes through unchanged.
    It uses the ProxyContext to access original request and response data.

    Example:

    ```python
    config = AdaptiveLLMProxyDebugStrategyConfig(enabled=True)
    strategies = [
        AdaptiveLLMProxyOpenAIClientStrategy(openai_config),
        AdaptiveLLMProxyRLDataLoggingStrategy(rl_config),
        AdaptiveLLMProxyDebugStrategy(config),  # prints at the end
    ]
    ```
    """

    def __init__(
        self,
        config: Optional[AdaptiveLLMProxyDebugStrategyConfig] = None,
    ) -> None:
        """
        Initialize the Debug strategy.

        Args:
            config: Strategy configuration. If None, uses default values (disabled).
        """
        if config is None:
            config = AdaptiveLLMProxyDebugStrategyConfig()

        self.config = config

    def _truncate_string(self, s: str) -> str:
        """Truncate a string if it exceeds the configured limit."""
        if self.config.truncate_content is None:
            return s
        if len(s) > self.config.truncate_content:
            return s[: self.config.truncate_content] + "...[truncated]"
        return s

    def _truncate_value(self, value: Any) -> Any:
        """Recursively truncate string values in a data structure."""
        if isinstance(value, str):
            return self._truncate_string(value)
        elif isinstance(value, dict):
            return {k: self._truncate_value(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [self._truncate_value(item) for item in value]
        return value

    def _format_for_print(self, data: Any) -> str:
        """Format data for printing."""
        try:
            # Try to convert to a serializable format
            if hasattr(data, "model_dump"):
                data = data.model_dump()
            elif hasattr(data, "to_dict"):
                data = data.to_dict()
            elif hasattr(data, "__dict__") and not isinstance(data, dict):
                data = vars(data)

            # Truncate content if configured
            data = self._truncate_value(data)

            # Format as JSON
            if self.config.pretty_print:
                return json.dumps(data, indent=2, default=str, ensure_ascii=False)
            else:
                return json.dumps(data, default=str, ensure_ascii=False)
        except Exception as e:
            return f"<Unable to serialize: {type(data).__name__} - {e}>"

    def _print_debug(self, ctx: "ProxyContext", data: Any) -> None:
        """Print debug info to terminal."""
        print(f"\n{'='*60}")
        print("[DEBUG STRATEGY OUTPUT]")
        print(f"{'='*60}")

        # Print original request from context metadata
        original_request = ctx.metadata.get("original_request")
        if original_request:
            print(f"Original Request: {self._format_for_print(original_request)}")

        # Print current data
        print(f"\nData: {self._format_for_print(data)}")

        print(f"{'='*60}\n")

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """Print debug info and pass through."""
        if self.config.enabled:
            self._print_debug(ctx, data)
        return data

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Print debug info and pass through."""
        if self.config.enabled:
            self._print_debug(ctx, data)
        return data
