"""OpenAI Client strategy for direct OpenAI SDK usage."""

import logging
from typing import TYPE_CHECKING, Any

from openai import OpenAI, AsyncOpenAI

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy
from nemo_switchyard.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)

if TYPE_CHECKING:
    from nemo_switchyard.proxy_context import ProxyContext


logger = logging.getLogger(__name__)


def _mask_api_key(api_key: str | None) -> str:
    """Mask API key for logging, showing only first 8 and last 4 chars."""
    if not api_key:
        return "<not set>"
    if len(api_key) <= 12:
        return "***"
    return f"{api_key[:8]}...{api_key[-4:]}"


class NemoSwitchyardOpenAIClientStrategy(NemoSwitchyardStrategy):
    """
    Strategy that uses the official OpenAI Python SDK to make LLM API calls.

    This strategy uses the official OpenAI SDK with custom base_url support
    (e.g., for NVIDIA NIM, Azure OpenAI, or other OpenAI-compatible APIs).

    Example:

    ```python
    config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key="your-api-key",
        base_url="https://inference-api-dev.nvidia.com/v1/responses"
    )
    strategy = NemoSwitchyardOpenAIClientStrategy(config)

    response = strategy.process(
        ctx,
        model="openai/gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
    )
    ```
    """

    def __init__(
        self,
        config: NemoSwitchyardOpenAIClientStrategyConfig,
    ) -> None:
        """
        Initialize the OpenAI Client strategy.

        Args:
            config: Strategy configuration with api_key and base_url.
        """
        self.config = config

        # Build client kwargs
        client_kwargs: dict[str, Any] = {}

        if config.api_key:
            client_kwargs["api_key"] = config.api_key

        if config.base_url:
            client_kwargs["base_url"] = config.base_url

        if config.timeout is not None:
            client_kwargs["timeout"] = config.timeout

        logger.info(
            f"OpenAI Client initialized: base_url={config.base_url}, "
            f"model={config.model or '<from request>'}, "
            f"api_key={_mask_api_key(config.api_key)}"
        )

        # Initialize sync and async clients
        self._client = OpenAI(**client_kwargs)
        self._async_client = AsyncOpenAI(**client_kwargs)

    def list_models(self) -> Any:
        """List models available from the OpenAI-compatible backend."""
        try:
            return self._client.models.list()
        except Exception as e:
            logger.error(f"Failed to list models: {type(e).__name__}: {e}")
            raise

    async def alist_models(self) -> Any:
        """Async: List models available from the OpenAI-compatible backend."""
        try:
            return await self._async_client.models.list()
        except Exception as e:
            logger.error(f"Failed to list models (async): {type(e).__name__}: {e}")
            raise

    def _prepare_request(self, data: dict[str, Any]) -> dict[str, Any]:
        """Prepare request data, applying model override if configured.
        
        Raises:
            ValueError: If no model is available (neither in config nor request).
        """
        # Make a copy to avoid mutating the original
        request_data = data.copy()

        # Remove internal proxy fields that shouldn't be sent to the backend
        # These are prefixed with "_proxy_" to indicate they are proxy-internal
        keys_to_remove = [k for k in request_data.keys() if k.startswith("_proxy_")]
        for key in keys_to_remove:
            del request_data[key]

        # Override model if configured
        if self.config.model:
            original_model = request_data.get("model", "<unknown>")
            request_data["model"] = self.config.model
            logger.debug(f"Model override: {original_model} -> {self.config.model}")

        # Validate model is present
        model = request_data.get("model")
        if not model:
            raise ValueError(
                "No model specified. Either configure a model in the strategy config "
                "or ensure the incoming request includes a 'model' field."
            )

        # Apply default max_tokens if not present in request
        if self.config.default_max_tokens and "max_tokens" not in request_data:
            request_data["max_tokens"] = self.config.default_max_tokens

        # Add stream_options.include_usage for streaming requests if configured
        # This allows capturing token usage from the final streaming chunk
        # Note: Some backends may not support this option (they'll ignore it or error)
        if request_data.get("stream") and self.config.include_stream_usage:
            stream_options = request_data.get("stream_options", {})
            if isinstance(stream_options, dict):
                stream_options["include_usage"] = True
                request_data["stream_options"] = stream_options

        return request_data

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Sync: Complete the request using the OpenAI client.

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI format.

        Returns:
            The completion response from the OpenAI API.
        """
        request_data = self._prepare_request(data)
        model = request_data.get("model", "<unknown>")
        stream = request_data.get("stream", False)
        logger.debug(f"OpenAI request: model={model}, stream={stream}")

        # Store the actual model used (after any override) in context metadata
        # This allows downstream strategies (e.g., logging) to capture the real model
        ctx.metadata["_proxy_actual_model"] = model

        try:
            response = self._client.chat.completions.create(**request_data)
            logger.debug(f"OpenAI response received for model={model}")
            return response
        except Exception as e:
            logger.error(f"OpenAI request failed: {type(e).__name__}: {e}")
            raise

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Async: Complete the request using the async OpenAI client.

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI format.

        Returns:
            The completion response from the OpenAI API.
        """
        request_data = self._prepare_request(data)
        model = request_data.get("model", "<unknown>")
        stream = request_data.get("stream", False)
        logger.debug(f"OpenAI async request: model={model}, stream={stream}")

        # Store the actual model used (after any override) in context metadata
        # This allows downstream strategies (e.g., logging) to capture the real model
        ctx.metadata["_proxy_actual_model"] = model

        try:
            response = await self._async_client.chat.completions.create(**request_data)
            logger.debug(f"OpenAI async response received for model={model}")
            return response
        except Exception as e:
            logger.error(f"OpenAI async request failed: {type(e).__name__}: {e}")
            raise
