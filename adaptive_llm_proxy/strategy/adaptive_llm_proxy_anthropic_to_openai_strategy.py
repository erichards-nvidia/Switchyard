"""Anthropic to OpenAI translator strategy.

Converts Anthropic Messages API format to OpenAI Chat Completions format
for internal processing. Should be placed at the start of the strategy chain
when accepting Anthropic inbound requests.
"""

from typing import Any, Optional

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_translator_strategy_config import AdaptiveLLMProxyTranslatorStrategyConfig
from adaptive_llm_proxy.translation import convert_anthropic_request_to_openai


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
        Initialize the Anthropic to OpenAI translator strategy.

        Args:
            config: Strategy configuration. If None, uses default values.
        """
        self.config = config or AdaptiveLLMProxyTranslatorStrategyConfig()

    def process(self, **kwargs: Any) -> dict[str, Any]:
        """
        Sync: Convert Anthropic request to OpenAI format.

        Args:
            **kwargs: Anthropic-format request parameters.
                Expected keys: messages, system, tools, tool_choice, model, etc.

        Returns:
            dict: OpenAI-format request kwargs to pass to the next strategy.
        """
        # Check if this is a response passthrough (post-processing chain)
        if "_response" in kwargs:
            return kwargs

        return self._translate_request(kwargs)

    async def aprocess(self, **kwargs: Any) -> dict[str, Any]:
        """
        Async: Convert Anthropic request to OpenAI format.

        Same as process() - translation is synchronous.

        Args:
            **kwargs: Anthropic-format request parameters.

        Returns:
            dict: OpenAI-format request kwargs to pass to the next strategy.
        """
        if "_response" in kwargs:
            return kwargs

        return self._translate_request(kwargs)

    def _translate_request(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Perform the actual translation."""
        # Extract Anthropic-specific fields
        messages = kwargs.get("messages", [])
        system = kwargs.get("system")
        tools = kwargs.get("tools")
        tool_choice = kwargs.get("tool_choice")
        model = kwargs.get("model")
        max_tokens = kwargs.get("max_tokens")
        temperature = kwargs.get("temperature")
        top_p = kwargs.get("top_p")
        top_k = kwargs.get("top_k")
        stop_sequences = kwargs.get("stop_sequences")
        stream = kwargs.get("stream")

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

        # Collect extra kwargs to pass through
        extra_kwargs = {}
        known_keys = {
            "messages", "system", "tools", "tool_choice", "model",
            "max_tokens", "temperature", "top_p", "top_k",
            "stop_sequences", "stream", "metadata",
        }
        if self.config.preserve_extra_fields:
            for key, value in kwargs.items():
                if key not in known_keys:
                    extra_kwargs[key] = value

        # Store original format marker for response translation
        extra_kwargs["_original_format"] = "anthropic"
        extra_kwargs["_original_model"] = model

        # Perform translation
        openai_kwargs = convert_anthropic_request_to_openai(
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
            **extra_kwargs,
        )

        return openai_kwargs
