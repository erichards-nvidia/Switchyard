"""LiteLLM strategy for unified LLM provider access."""

import os
from typing import TYPE_CHECKING, Any, Awaitable, Callable

import litellm

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.proxy_context import ProxyContext


class NemoSwitchyardLiteLLMStrategy(NemoSwitchyardStrategy):
    """
    Strategy that uses LiteLLM for unified LLM provider access.
    
    LiteLLM provides a unified interface to 100+ LLM providers including
    OpenAI, Anthropic, Azure, Cohere, Hugging Face, and many more.
    
    This strategy is typically used as the final strategy in the chain
    to make the actual LLM API call.
    
    Configuration is done the standard LiteLLM way via environment variables:
    - OPENAI_API_KEY for OpenAI
    - ANTHROPIC_API_KEY for Anthropic
    - etc.
    
    Example:
    
    ```python
    import os
    os.environ["OPENAI_API_KEY"] = "your-openai-key"
    
    strategy = NemoSwitchyardLiteLLMStrategy()
    
    response = strategy.process(
        ctx,
        model="openai/gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
    )
    ```
    """
    
    def __init__(
        self,
        completion_fn: Callable[..., Any] | None = None,
        acompletion_fn: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        """
        Initialize the LiteLLM strategy.
        
        Args:
            completion_fn: Optional sync completion callable. Defaults to litellm.completion.
            acompletion_fn: Optional async completion callable. Defaults to litellm.acompletion.
        """
        self._completion = completion_fn or litellm.completion
        self._acompletion = acompletion_fn or litellm.acompletion
    
    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Sync: Complete the request using LiteLLM.

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI format.

        Returns:
            The completion response from LiteLLM.
        """
        # Override model with TARGET_MODEL (defaults to nvidia/openai/gpt-oss-120b)
        target_model = os.environ.get("TARGET_MODEL", "nvidia/openai/gpt-oss-120b")
        if target_model:
            data["model"] = target_model

        # Add api_base from environment if not already set
        if "api_base" not in data:
            api_base = os.environ.get("OPENAI_API_BASE")
            if api_base:
                data["api_base"] = api_base
                # Auto-prefix model with openai/ for custom OpenAI-compatible endpoints
                model = data.get("model", "")
                if model and not model.startswith("openai/"):
                    data["model"] = f"openai/{model}"

        return self._completion(**data)

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Async: Complete the request using LiteLLM.

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI format.

        Returns:
            The completion response from LiteLLM.
        """
        # Override model with TARGET_MODEL (defaults to nvidia/openai/gpt-oss-120b)
        target_model = os.environ.get("TARGET_MODEL", "nvidia/openai/gpt-oss-120b")
        if target_model:
            data["model"] = target_model

        # Add api_base from environment if not already set
        if "api_base" not in data:
            api_base = os.environ.get("OPENAI_API_BASE")
            if api_base:
                data["api_base"] = api_base
                # Auto-prefix model with openai/ for custom OpenAI-compatible endpoints
                model = data.get("model", "")
                if model and not model.startswith("openai/"):
                    data["model"] = f"openai/{model}"

        return await self._acompletion(**data)
