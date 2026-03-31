"""OpenAI to Anthropic translator strategy.

Converts OpenAI Chat Completions format responses back to Anthropic Messages
API format. Should be placed at the end of the strategy chain when the
inbound request was Anthropic format.
"""

from typing import TYPE_CHECKING, Any, Optional

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy
from nemo_switchyard.config.nemo_switchyard_translator_strategy_config import NemoSwitchyardTranslatorStrategyConfig
from nemo_switchyard.translation import convert_openai_response_to_anthropic

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext


class NemoSwitchyardOpenAIToAnthropicStrategy(NemoSwitchyardStrategy):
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
        NemoSwitchyardAnthropicToOpenAIStrategy(),  # First: translate
        NemoSwitchyardOpenAIClientStrategy(cfg),    # Then: call LLM
        NemoSwitchyardOpenAIToAnthropicStrategy(), # Finally: translate back
    ]
    ```
    """

    def __init__(
        self,
        config: Optional[NemoSwitchyardTranslatorStrategyConfig] = None,
    ) -> None:
        """
        Initialize the OpenAI to Anthropic translator strategy.

        Args:
            config: Strategy configuration. If None, uses default values.
        """
        self.config = config or NemoSwitchyardTranslatorStrategyConfig()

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
