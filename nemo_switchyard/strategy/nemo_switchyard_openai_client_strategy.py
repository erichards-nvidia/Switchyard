"""OpenAI Client strategy for direct OpenAI SDK usage."""

import inspect
import logging
from typing import TYPE_CHECKING, Any

import openai

from nemo_switchyard.config.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.core.llm_client import OpenAILLMClient, mask_api_key
from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext


logger = logging.getLogger(__name__)


def _get_sdk_accepted_params() -> set[str]:
    """Inspect the OpenAI SDK to get the set of accepted params for create()."""
    sig = inspect.signature(openai.resources.chat.completions.Completions.create)
    return {p for p in sig.parameters if p != "self"}


# Cached at module load — the SDK signature won't change at runtime.
_SDK_ACCEPTED_PARAMS = _get_sdk_accepted_params()


class NemoSwitchyardOpenAIClientStrategy(NemoSwitchyardStrategy):
    """
    Strategy that uses the official OpenAI Python SDK to make LLM API calls.

    This strategy uses the official OpenAI SDK with custom base_url support
    (e.g., for NVIDIA NIM, Azure OpenAI, or other OpenAI-compatible APIs).

    The LLM client can be provided explicitly or created from the config:

    ```python
    # From config (creates its own client):
    strategy = NemoSwitchyardOpenAIClientStrategy(config)

    # With explicit client (e.g. shared across strategies):
    client = OpenAILLMClient(api_key="...", base_url="...")
    strategy = NemoSwitchyardOpenAIClientStrategy(config, client=client)
    ```
    """

    def __init__(
        self,
        config: NemoSwitchyardOpenAIClientStrategyConfig,
        client: OpenAILLMClient | None = None,
    ) -> None:
        self.config = config
        self._backend = client or OpenAILLMClient(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

        logger.info(
            "OpenAI Client strategy initialized: base_url=%s, "
            "model=%s, api_key=%s",
            config.base_url,
            config.model or "<from request>",
            mask_api_key(config.api_key),
        )

    def list_models(self) -> Any:
        """List models available from the OpenAI-compatible backend."""
        try:
            return self._backend.list_models()
        except Exception as e:
            logger.error("Failed to list models: %s: %s", type(e).__name__, e)
            raise

    async def alist_models(self) -> Any:
        """Async: List models available from the OpenAI-compatible backend."""
        try:
            return await self._backend.alist_models()
        except Exception as e:
            logger.error("Failed to list models (async): %s: %s", type(e).__name__, e)
            raise

    def _prepare_request(self, data: dict[str, Any]) -> dict[str, Any]:
        """Prepare request data, applying model override if configured.

        Strips proxy-internal keys and any params not accepted by the OpenAI SDK.

        Raises:
            ValueError: If no model is available (neither in config nor request).
        """
        request_data = {}
        stripped = []
        for k, v in data.items():
            if k.startswith("_proxy_"):
                continue
            if k not in _SDK_ACCEPTED_PARAMS:
                stripped.append(k)
                continue
            request_data[k] = v

        if stripped:
            logger.info("Stripped params not accepted by OpenAI SDK: %s", stripped)

        if self.config.model:
            original_model = request_data.get("model", "<unknown>")
            request_data["model"] = self.config.model
            logger.debug("Model override: %s -> %s", original_model, self.config.model)

        model = request_data.get("model")
        if not model:
            raise ValueError(
                "No model specified. Either configure a model in the strategy config "
                "or ensure the incoming request includes a 'model' field."
            )

        if self.config.default_max_tokens and "max_tokens" not in request_data:
            request_data["max_tokens"] = self.config.default_max_tokens

        if request_data.get("stream") and self.config.include_stream_usage:
            stream_options = request_data.get("stream_options", {})
            if isinstance(stream_options, dict):
                stream_options["include_usage"] = True
                request_data["stream_options"] = stream_options

        return request_data

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """Sync: Complete the request using the OpenAI client."""
        request_data = self._prepare_request(data)
        model = request_data.get("model", "<unknown>")
        stream = request_data.get("stream", False)
        logger.debug("OpenAI request: model=%s, stream=%s", model, stream)

        ctx.metadata["_proxy_actual_model"] = model

        try:
            response = self._backend.completion(**request_data)
            logger.debug("OpenAI response received for model=%s", model)
            return response
        except Exception as e:
            logger.error("OpenAI request failed: %s: %s", type(e).__name__, e)
            raise

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Async: Complete the request using the async OpenAI client."""
        request_data = self._prepare_request(data)
        model = request_data.get("model", "<unknown>")
        stream = request_data.get("stream", False)
        logger.debug("OpenAI async request: model=%s, stream=%s", model, stream)

        ctx.metadata["_proxy_actual_model"] = model

        try:
            response = await self._backend.acompletion(**request_data)
            logger.debug("OpenAI async response received for model=%s", model)
            return response
        except Exception as e:
            logger.error("OpenAI async request failed: %s: %s", type(e).__name__, e)
            raise
