"""OpenAI to Anthropic translator strategy.

Converts OpenAI Chat Completions format responses back to Anthropic Messages
API format. Should be placed at the end of the strategy chain when the
inbound request was Anthropic format.
"""

from typing import Any, Optional

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_translator_strategy_config import AdaptiveLLMProxyTranslatorStrategyConfig
from adaptive_llm_proxy.translation import convert_openai_response_to_anthropic


class AdaptiveLLMProxyOpenAIToAnthropicStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that converts OpenAI responses to Anthropic Messages format.

    This strategy should be placed AFTER routing/LLM strategies in the chain.
    It transforms OpenAI Chat Completions responses into Anthropic Messages
    format, including:
    - content string → text blocks
    - tool_calls → tool_use blocks
    - finish_reason → stop_reason

    This strategy expects to receive a response object via the _response key
    (similar to the Stats strategy).

    Example:

    ```python
    config = AdaptiveLLMProxyConfig(
        strategies=[
            AdaptiveLLMProxyStrategyEnum.ANTHROPIC_TO_OPENAI,  # First: translate
            AdaptiveLLMProxyStrategyEnum.LITELLM,             # Then: call LLM
            AdaptiveLLMProxyStrategyEnum.OPENAI_TO_ANTHROPIC, # Finally: translate back
        ],
    )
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

    def process(self, **kwargs: Any) -> Any:
        """
        Sync: Convert OpenAI response to Anthropic format.

        Args:
            **kwargs: Should contain '_response' key with the OpenAI response.
                May also contain '_original_format' and '_original_model'.

        Returns:
            Anthropic-format response dict, or passthrough if not applicable.
        """
        response = kwargs.get("_response")

        if response is None:
            # No response to translate, pass kwargs through
            return kwargs

        # Check if we should translate (only if original was Anthropic)
        original_format = kwargs.get("_original_format")
        if original_format != "anthropic":
            # Not from Anthropic, return response unchanged
            return response

        return self._translate_response(response, kwargs)

    async def aprocess(self, **kwargs: Any) -> Any:
        """
        Async: Convert OpenAI response to Anthropic format.

        Same as process() - translation is synchronous.

        Args:
            **kwargs: Should contain '_response' key with the OpenAI response.

        Returns:
            Anthropic-format response dict, or passthrough if not applicable.
        """
        return self.process(**kwargs)

    def _translate_response(
        self,
        response: Any,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Perform the actual response translation."""
        # Get original model name if available
        model = kwargs.get("_original_model")

        # Convert response
        anthropic_response = convert_openai_response_to_anthropic(
            response=response,
            model=model,
        )

        return anthropic_response
