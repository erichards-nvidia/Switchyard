"""OpenAI Client strategy for direct OpenAI SDK usage."""

from typing import TYPE_CHECKING, Any, Optional

from openai import OpenAI, AsyncOpenAI

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_openai_client_strategy_config import (
    AdaptiveLLMProxyOpenAIClientStrategyConfig,
)

if TYPE_CHECKING:
    from adaptive_llm_proxy.proxy_context import ProxyContext


class AdaptiveLLMProxyOpenAIClientStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that uses the official OpenAI Python SDK to make LLM API calls.

    This strategy is an alternative to LiteLLMStrategy for cases where you want
    direct OpenAI SDK usage with custom base_url support (e.g., for NVIDIA NIM,
    Azure OpenAI, or other OpenAI-compatible APIs).

    Example:

    ```python
    config = AdaptiveLLMProxyOpenAIClientStrategyConfig(
        api_key="your-api-key",
        base_url="https://inference-api-dev.nvidia.com/v1/responses"
    )
    strategy = AdaptiveLLMProxyOpenAIClientStrategy(config)

    response = strategy.process(
        ctx,
        model="openai/gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
    )
    ```
    """

    def __init__(
        self,
        config: Optional[AdaptiveLLMProxyOpenAIClientStrategyConfig] = None,
    ) -> None:
        """
        Initialize the OpenAI Client strategy.

        Args:
            config: Strategy configuration. If None, uses default values
                    (falls back to environment variables).
        """
        if config is None:
            config = AdaptiveLLMProxyOpenAIClientStrategyConfig()

        self.config = config

        # Build client kwargs
        client_kwargs: dict[str, Any] = {}

        api_key = config.get_api_key()
        if api_key:
            client_kwargs["api_key"] = api_key

        base_url = config.get_base_url()
        if base_url:
            client_kwargs["base_url"] = base_url

        if config.timeout is not None:
            client_kwargs["timeout"] = config.timeout

        # Initialize sync and async clients
        self._client = OpenAI(**client_kwargs)
        self._async_client = AsyncOpenAI(**client_kwargs)

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Sync: Complete the request using the OpenAI client.

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI format.

        Returns:
            The completion response from the OpenAI API.
        """
        return self._client.chat.completions.create(**data)

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Async: Complete the request using the async OpenAI client.

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI format.

        Returns:
            The completion response from the OpenAI API.
        """
        return await self._async_client.chat.completions.create(**data)
