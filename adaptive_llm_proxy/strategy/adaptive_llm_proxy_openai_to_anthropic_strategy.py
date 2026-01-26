"""OpenAI to Anthropic translator strategy.

Converts OpenAI Chat Completions format responses back to Anthropic Messages
API format. Should be placed at the end of the strategy chain when the
inbound request was Anthropic format.
"""

from typing import TYPE_CHECKING, Any, Optional

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_translator_strategy_config import AdaptiveLLMProxyTranslatorStrategyConfig
from adaptive_llm_proxy.translation import convert_openai_response_to_anthropic

if TYPE_CHECKING:
    from adaptive_llm_proxy.proxy_context import ProxyContext


class AdaptiveLLMProxyOpenAIToAnthropicStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that converts OpenAI responses to Anthropic Messages format.

    This strategy should be placed AFTER routing/LLM strategies in the chain.
    It transforms OpenAI Chat Completions responses into Anthropic Messages
    format, including:
    - content string → text blocks
    - tool_calls → tool_use blocks
    - finish_reason → stop_reason

    Uses ctx.response to get the OpenAI response and ctx.original_request
    for metadata.

    Example:

    ```python
    strategies = [
        AdaptiveLLMProxyAnthropicToOpenAIStrategy(),  # First: translate
        AdaptiveLLMProxyLiteLLMStrategy(),           # Then: call LLM
        AdaptiveLLMProxyOpenAIToAnthropicStrategy(), # Finally: translate back
    ]
    ```
    """

    def __init__(
        self,
        config: Optional[AdaptiveLLMProxyTranslatorStrategyConfig] = None,
    ) -> None:
        """
        Initialize the OpenAI to Anthropic translator strategy.

        Args:
            config: Strategy configuration. If None, uses default values.
        """
        self.config = config or AdaptiveLLMProxyTranslatorStrategyConfig()

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Convert OpenAI response to Anthropic format.

        Args:
            ctx: The shared proxy context with metadata.
            data: The OpenAI response object.

        Returns:
            Anthropic-format response dict, or data unchanged if not applicable.
        """
        # Check if we should translate (only if original was Anthropic)
        original_format = ctx.metadata.get("_original_format")
        if original_format != "anthropic":
            # Not from Anthropic, return data unchanged
            return data

        return self._translate_response(data, ctx)

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Convert OpenAI response to Anthropic format."""
        return self.process(ctx, data)

    def _translate_response(self, response: Any, ctx: "ProxyContext") -> dict[str, Any]:
        """Perform the actual response translation."""
        # Get original model name if available
        model = ctx.metadata.get("_original_model")

        # Convert response
        anthropic_response = convert_openai_response_to_anthropic(
            response=response,
            model=model,
        )

        return anthropic_response
