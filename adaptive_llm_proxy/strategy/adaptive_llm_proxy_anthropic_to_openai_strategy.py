"""Anthropic to OpenAI translator strategy.

Converts Anthropic Messages API format to OpenAI Chat Completions format
for internal processing. Should be placed at the start of the strategy chain
when accepting Anthropic inbound requests.
"""

from typing import TYPE_CHECKING, Any, Optional

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_translator_strategy_config import AdaptiveLLMProxyTranslatorStrategyConfig
from adaptive_llm_proxy.translation import convert_anthropic_request_to_openai

if TYPE_CHECKING:
    from adaptive_llm_proxy.proxy_context import ProxyContext


class AdaptiveLLMProxyAnthropicToOpenAIStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that converts Anthropic Messages API requests to OpenAI format.

    This strategy should be placed BEFORE routing/LLM strategies in the chain.
    It transforms inbound Anthropic-format kwargs into OpenAI Chat Completions
    format, including:
    - system prompt → system message
    - content blocks → content strings
    - tool_use blocks → tool_calls
    - tool_result blocks → tool messages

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
        Initialize the Anthropic to OpenAI translator strategy.

        Args:
            config: Strategy configuration. If None, uses default values.
        """
        self.config = config or AdaptiveLLMProxyTranslatorStrategyConfig()

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Convert Anthropic request to OpenAI format.

        Args:
            ctx: The shared proxy context.
            data: Anthropic-format request dict, or response passthrough.

        Returns:
            OpenAI-format request dict, or data unchanged if not a request dict.
        """
        # If not a dict, pass through (likely a response)
        if not isinstance(data, dict):
            return data

        return self._translate_request(data)

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Convert Anthropic request to OpenAI format."""
        return self.process(ctx, data)

    def _translate_request(self, data: dict[str, Any]) -> dict[str, Any]:
        """Perform the actual translation."""
        # Extract Anthropic-specific fields
        messages = data.get("messages", [])
        system = data.get("system")
        tools = data.get("tools")
        tool_choice = data.get("tool_choice")
        model = data.get("model")
        max_tokens = data.get("max_tokens")
        temperature = data.get("temperature")
        top_p = data.get("top_p")
        top_k = data.get("top_k")
        stop_sequences = data.get("stop_sequences")
        stream = data.get("stream")

        # Normalize messages to dicts if they are Pydantic models
        normalized_messages = []
        for msg in messages:
            if hasattr(msg, "model_dump"):
                normalized_messages.append(msg.model_dump())
            elif hasattr(msg, "dict"):
                normalized_messages.append(msg.dict())
            elif isinstance(msg, dict):
                normalized_messages.append(msg)
            else:
                normalized_messages.append({"role": "user", "content": str(msg)})

        # Collect extra data to pass through
        extra_data = {}
        known_keys = {
            "messages", "system", "tools", "tool_choice", "model",
            "max_tokens", "temperature", "top_p", "top_k",
            "stop_sequences", "stream", "metadata",
        }
        if self.config.preserve_extra_fields:
            for key, value in data.items():
                if key not in known_keys:
                    extra_data[key] = value

        # Store original format marker for response translation
        extra_data["_original_format"] = "anthropic"
        extra_data["_original_model"] = model

        # Perform translation
        openai_data = convert_anthropic_request_to_openai(
            messages=normalized_messages,
            system=system,
            tools=tools,
            tool_choice=tool_choice,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_sequences=stop_sequences,
            stream=stream,
            **extra_data,
        )

        return openai_data
