"""V2 backend that calls `/v1/messages` directly, no format translation.

Counterpart to :class:`OpenAILLMBackend`, but for backends that speak
the Anthropic Messages API natively (e.g. `aws/anthropic/*` and
`azure/anthropic/*` models on NVIDIA Inference Hub). When the backend
accepts Anthropic-shaped requests and returns Anthropic-shaped
responses, we can skip the Anthropic↔OpenAI-Chat round-trip that
:class:`OpenAILLMBackend` applies.

Declares Anthropic as its only supported request type. Non-Anthropic
inbound (OpenAI Chat) is normalized via
``ChatRequestTranslationEngine.to_any_of`` — which already knows how
to translate OpenAI Chat → Anthropic. Responses API inbound raises
``NotImplementedError`` until someone wires that translation.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from anthropic import AsyncAnthropic

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.foundation.chat_request.base import ChatRequest, ChatRequestType
from nemo_switchyard.foundation.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicResponseStream,
    AnthropicStreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.base import ChatResponse
from nemo_switchyard.foundation.infra.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.translation.request_engine import (
    ChatRequestTranslationEngine,
)

log = logging.getLogger(__name__)


class AnthropicNativeLLMBackend(LLMBackend):
    """Backend that POSTs to an Anthropic-compatible ``/v1/messages`` endpoint.

    Normalizes inbound requests to :class:`AnthropicChatRequest` and
    calls ``AsyncAnthropic.messages.create``. Returns
    :class:`AnthropicChatResponse` (non-stream) or
    :class:`AnthropicStreamingChatResponse` (stream).

    Optional :class:`LLMBackendTuning` applies two per-request
    transformations before the upstream call:

    * ``max_output_tokens`` — injected as ``body["max_tokens"]`` only
      when the client's body carries no ``max_tokens``.  Anthropic
      requires ``max_tokens``, so this doubles as a safety net.
    * ``reasoning_effort`` — translated to Anthropic's native
      adaptive thinking + ``output_config.effort`` pattern (the
      recommended shape on Claude Opus 4.6 / 4.7 and Sonnet 4.6):

      * :attr:`ReasoningEffort.DISABLED` sets
        ``body["thinking"] = {"type": "disabled"}``.
      * :attr:`ReasoningEffort.LOW` / ``MEDIUM`` / ``HIGH`` /
        ``XHIGH`` / ``MAX`` set
        ``body["thinking"] = {"type": "adaptive"}`` and
        ``body["output_config"]["effort"] = value``.  A caller-supplied
        ``output_config`` with other keys is preserved.
      * ``None`` (passthrough) leaves ``body["thinking"]`` and
        ``body["output_config"]`` alone.

      Regardless of the tuning, ``body["reasoning_effort"]`` is
      *always* stripped because it is not a valid Anthropic field and
      the SDK's runtime validator rejects it.

    Model compatibility: this backend is built for **Claude Opus 4.6
    / 4.7 and Claude Sonnet 4.6**.  ``XHIGH`` is Opus 4.7 only; older
    models in the 4.x range reject the effort parameter or adaptive
    thinking entirely.  Callers targeting older Claude models should
    set ``reasoning_effort=None`` and write ``body["thinking"]``
    explicitly.
    """

    def __init__(
        self,
        client: AsyncAnthropic,
        tuning: LLMBackendTuning | None = None,
    ) -> None:
        self._client = client
        self._tuning = tuning or LLMBackendTuning()
        # Discover the installed SDK's accepted ``messages.create``
        # kwargs once. ``AsyncMessages.create`` does runtime kwarg
        # validation and raises ``TypeError`` for unknown fields —
        # Claude Code sends newer Anthropic fields like
        # ``context_management`` that may not yet be in the installed
        # SDK's TypedDict. Anything the SDK doesn't name we shuttle
        # through ``extra_body``, which the SDK merges into the wire
        # payload without validation.
        self._sdk_known_kwargs: frozenset[str] = frozenset(
            inspect.signature(client.messages.create).parameters.keys(),
        )

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.ANTHROPIC]

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        normalized = ChatRequestTranslationEngine.to_any_of(
            request, self.supported_request_types,
        )
        assert isinstance(normalized, AnthropicChatRequest)  # noqa: S101
        anthropic_request = normalized

        body = dict(anthropic_request.body)
        self._apply_tuning(body)

        model = body.get("model", "<unknown>")
        is_stream = bool(body.get("stream"))
        ctx.metadata["_proxy_actual_model"] = model
        log.debug(
            "AnthropicNativeLLMBackend: model=%s, stream=%s", model, is_stream,
        )

        kwargs = self._split_kwargs(body)

        # ``**kwargs`` dispatch can't prove which create() overload it hits;
        # runtime shape matches and the SDK validates server-side.
        result = await self._client.messages.create(**kwargs)  # type: ignore[call-overload]

        if is_stream:
            return AnthropicStreamingChatResponse(AnthropicResponseStream(result))
        return AnthropicChatResponse(result)

    # ------------------------------------------------------------------
    # Tuning application (private)
    # ------------------------------------------------------------------

    def _apply_tuning(self, body: dict[str, object]) -> None:
        """Apply :class:`LLMBackendTuning` to the outgoing body in-place.

        Also strips ``body["reasoning_effort"]`` unconditionally: it is
        an OpenAI-only key that would fail Anthropic's SDK validator.

        Uses ``dict[str, object]`` rather than ``dict[str, Any]`` so
        new code doesn't add to the codebase's ``explicit-any``
        backlog.  The shape we read/write through this method is
        str-keyed and values are a mix of primitives and nested
        dicts — all subtypes of :class:`object`.
        """
        # --- reasoning_effort is never valid on Anthropic; strip
        # regardless of tuning. ---
        removed = body.pop("reasoning_effort", None)
        if removed is not None:
            log.debug(
                "AnthropicNativeLLMBackend: stripped OpenAI-only "
                "reasoning_effort=%r from body", removed,
            )

        # --- max_output_tokens: only inject when client omitted
        # ``max_tokens``. ---
        if self._tuning.max_output_tokens is not None:
            if "max_tokens" not in body:
                body["max_tokens"] = self._tuning.max_output_tokens
                log.debug(
                    "AnthropicNativeLLMBackend: injected max_tokens=%d "
                    "(tuning fallback)",
                    self._tuning.max_output_tokens,
                )

        # --- reasoning_effort → adaptive thinking + output_config.effort ---
        effort = self._tuning.reasoning_effort
        if effort is None:
            return  # passthrough — leave thinking / output_config alone
        if effort is ReasoningEffort.DISABLED:
            body["thinking"] = {"type": "disabled"}
            log.debug(
                "AnthropicNativeLLMBackend: set thinking=disabled "
                "(tuning=DISABLED)",
            )
            return
        # LOW / MEDIUM / HIGH / XHIGH / MAX → adaptive thinking plus
        # ``output_config.effort``.  Preserve any sibling keys the
        # caller may have set under ``output_config`` (the effort
        # parameter coexists with other config fields).
        body["thinking"] = {"type": "adaptive"}
        existing_cfg = body.get("output_config")
        if isinstance(existing_cfg, dict):
            existing_cfg["effort"] = effort.value
        else:
            body["output_config"] = {"effort": effort.value}
        log.debug(
            "AnthropicNativeLLMBackend: set thinking=adaptive + "
            "output_config.effort=%r (tuning)",
            effort.value,
        )

    def _split_kwargs(self, body: dict[str, Any]) -> dict[str, Any]:
        """Route unknown-to-SDK fields through ``extra_body``.

        Keeps every field the SDK recognizes as a direct kwarg (so the
        SDK can validate, URL-construct, etc.). Everything else (newer
        Anthropic fields like ``context_management``, future beta
        fields, anything the installed SDK version is behind on) lands
        in ``extra_body``, which the SDK forwards to the server
        verbatim.
        """
        kwargs: dict[str, Any] = {}
        extras: dict[str, Any] = {}
        for key, value in body.items():
            if key in self._sdk_known_kwargs:
                kwargs[key] = value
            else:
                extras[key] = value
        if extras:
            # Preserve any user-supplied extra_body (unlikely from
            # Claude Code, but don't overwrite if it appears).
            existing = kwargs.get("extra_body")
            if isinstance(existing, dict):
                kwargs["extra_body"] = {**existing, **extras}
            else:
                kwargs["extra_body"] = extras
        return kwargs
