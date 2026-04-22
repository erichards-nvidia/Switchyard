"""Unified LLM client abstractions for making API calls.

Provides consistent wrappers around the OpenAI SDK and LiteLLM so that
strategies don't duplicate client creation and call plumbing.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from openai import AsyncOpenAI, OpenAI

if TYPE_CHECKING:
    from openai import AsyncStream, Stream
    from openai.pagination import AsyncPage, SyncPage
    from openai.types import Model
    from openai.types.chat import ChatCompletion, ChatCompletionChunk
    from openai.types.responses import Response, ResponseStreamEvent

logger = logging.getLogger(__name__)


def mask_api_key(api_key: str | None) -> str:
    """Mask an API key for safe logging, showing only first 8 and last 4 chars."""
    if not api_key:
        return "<not set>"
    if len(api_key) <= 12:
        return "***"
    return f"{api_key[:8]}...{api_key[-4:]}"


class DictAsObj:
    """Thin wrapper that gives attribute access to a nested dict.

    Used to wrap translated Anthropic responses so that code expecting
    SDK response objects (e.g. ``response.usage.prompt_tokens``) works
    without changes.  Also supports ``model_dump()`` and ``to_dict()``
    so that the endpoint serialisation layer (which checks for these
    methods) can convert the object back to a plain dict.
    """

    _raw: dict[str, Any]

    def __init__(self, d: dict[str, Any]) -> None:
        self._raw = d
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, DictAsObj(v))
            elif isinstance(v, list):
                setattr(self, k, [
                    DictAsObj(i) if isinstance(i, dict) else i for i in v
                ])
            else:
                setattr(self, k, v)

    def model_dump(self) -> dict[str, Any]:
        """Return the original dict (matches OpenAI SDK convention)."""
        return self._raw

    def to_dict(self) -> dict[str, Any]:
        """Return the original dict."""
        return self._raw

    def __repr__(self) -> str:
        return f"DictAsObj({self._raw})"


# ---------------------------------------------------------------------------
# OpenAI SDK client
# ---------------------------------------------------------------------------


class OpenAILLMClient:
    """Client that wraps the official OpenAI Python SDK.

    Works with any OpenAI-compatible API (OpenAI, NVIDIA NIM, Azure,
    vLLM, etc.) by accepting a custom ``base_url``.
    """

    client: OpenAI
    async_client: AsyncOpenAI

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        client_kwargs: dict[str, Any] = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        if timeout is not None:
            client_kwargs["timeout"] = timeout

        self.client = OpenAI(**client_kwargs)
        self.async_client = AsyncOpenAI(**client_kwargs)

        logger.info(
            "OpenAILLMClient initialized: base_url=%s, api_key=%s",
            base_url, mask_api_key(api_key),
        )

    def completion(
        self, **request_data: Any,
    ) -> ChatCompletion | Stream[ChatCompletionChunk]:
        """Sync chat completion via the OpenAI SDK."""
        return self.client.chat.completions.create(**request_data)

    async def acompletion(
        self, **request_data: Any,
    ) -> ChatCompletion | AsyncStream[ChatCompletionChunk]:
        """Async chat completion via the OpenAI SDK."""
        return await self.async_client.chat.completions.create(**request_data)

    def responses(
        self, **request_data: Any,
    ) -> Response | Stream[ResponseStreamEvent]:
        """Sync Responses API call via the OpenAI SDK.

        Wraps ``client.responses.create(...)``.  Returns a ``Response``
        for non-streaming calls or a ``Stream[ResponseStreamEvent]``
        when ``stream=True``.
        """
        return self.client.responses.create(**request_data)

    async def aresponses(
        self, **request_data: Any,
    ) -> Response | AsyncStream[ResponseStreamEvent]:
        """Async Responses API call via the OpenAI SDK.

        Wraps ``async_client.responses.create(...)``.  Returns a
        ``Response`` for non-streaming calls or an
        ``AsyncStream[ResponseStreamEvent]`` when ``stream=True``.
        """
        return await self.async_client.responses.create(**request_data)

    def list_models(self) -> SyncPage[Model]:
        """List available models (sync)."""
        return self.client.models.list()

    async def alist_models(self) -> AsyncPage[Model]:
        """List available models (async)."""
        return await self.async_client.models.list()


# ---------------------------------------------------------------------------
# Anthropic HTTP client (non-streaming, via httpx)
# ---------------------------------------------------------------------------


class AnthropicHTTPClient:
    """Client for Anthropic-format APIs via raw httpx.

    Translates OpenAI-format requests to Anthropic Messages format,
    POSTs to the endpoint, and converts the response back to OpenAI
    format.  Non-streaming only.
    """

    api_base: str
    api_key: str
    model_name: str | None
    timeout: float
    anthropic_version: str

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout: float | None = None,
        anthropic_version: str = "2023-06-01",
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key or ""
        self.model_name = model_name
        self.timeout = timeout or 600.0
        self.anthropic_version = anthropic_version

        logger.info(
            "AnthropicHTTPClient initialized: base_url=%s, api_key=%s",
            self.api_base, mask_api_key(api_key),
        )

    async def acompletion(
        self, *, backend_model: str, request_data: dict[str, Any],
    ) -> DictAsObj:
        """Async: translate to Anthropic format, call, translate back.

        Returns a :class:`DictAsObj` wrapping the OpenAI-format response
        dict so that attribute-style access works (``response.usage.prompt_tokens``).
        """
        import httpx

        from nemo_switchyard.foundation.translation.anthropic_openai import (
            convert_anthropic_response_to_openai,
            convert_openai_request_to_anthropic,
        )

        anthropic_request = convert_openai_request_to_anthropic(
            messages=request_data.get("messages", []),
            model=backend_model,
            # Generous default for coding workloads.  The Anthropic server
            # clamps this to the model's real output ceiling, so oversizing
            # is harmless; a small default would silently truncate long
            # diffs or whole-file rewrites.
            max_tokens=request_data.get("max_tokens", 128_000),
            temperature=request_data.get("temperature"),
            top_p=request_data.get("top_p"),
            stop=request_data.get("stop"),
            stream=False,
            tools=request_data.get("tools"),
            tool_choice=request_data.get("tool_choice"),
        )

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }

        logger.info(
            "Calling Anthropic API: %s/v1/messages model=%s",
            self.api_base, backend_model,
        )

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.api_base}/v1/messages",
                json=anthropic_request,
                headers=headers,
            )
            resp.raise_for_status()
            anthropic_resp: dict[str, Any] = resp.json()

        openai_resp_dict = convert_anthropic_response_to_openai(
            anthropic_resp, model=backend_model,
        )
        return DictAsObj(openai_resp_dict)


# ---------------------------------------------------------------------------
# LiteLLM client
# ---------------------------------------------------------------------------

_SELF_CONFIGURED_PROVIDERS = frozenset({"hosted_vllm", "ollama", "ollama_chat"})
"""Providers that resolve credentials from their own env vars and must NOT
receive the global api_base/api_key which would override them."""


class LiteLLMClient:
    """Client that wraps LiteLLM's module-level completion functions.

    Handles the ``drop_params`` flag and per-provider credential
    resolution so that callers don't need to repeat the logic.
    """

    api_base: str | None
    api_key: str | None

    def __init__(
        self,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.api_base = api_base
        self.api_key = api_key

    def _build_extra(self, model: str | None = None) -> dict[str, Any]:
        """Build extra kwargs for litellm calls.

        When *model* uses a provider that manages its own credentials
        via env vars (e.g. ``hosted_vllm/...``), the global api_base
        and api_key are omitted so LiteLLM resolves the correct
        per-provider values.
        """
        import litellm
        litellm.drop_params = True

        skip_global = False
        if model:
            provider = model.split("/")[0] if "/" in model else ""
            if provider in _SELF_CONFIGURED_PROVIDERS:
                skip_global = True

        extra: dict[str, Any] = {}
        if not skip_global:
            if self.api_base is not None:
                extra["api_base"] = self.api_base
            if self.api_key is not None:
                extra["api_key"] = self.api_key
        return extra

    def completion(self, **request_data: Any) -> Any:
        """Sync chat completion via LiteLLM."""
        from litellm import completion
        return completion(**self._build_extra(request_data.get("model")), **request_data)

    async def acompletion(self, **request_data: Any) -> Any:
        """Async chat completion via LiteLLM."""
        from litellm import acompletion
        return await acompletion(**self._build_extra(request_data.get("model")), **request_data)

    async def aresponses(self, **request_data: Any) -> Any:
        """Async Responses API call via LiteLLM."""
        from litellm import aresponses
        return await aresponses(**self._build_extra(request_data.get("model")), **request_data)
