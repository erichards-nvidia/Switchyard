"""OpenAI Chat Completions LLM backend."""

from __future__ import annotations

import logging

from openai import AsyncStream

from nemo_switchyard.core.llm_client import OpenAILLMClient
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import ChatRequest, ChatRequestType
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_response.base import ChatResponse
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
    OPENAI_UNSUPPORTED_REASONING_EFFORTS,
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.translation.request_engine import ChatRequestTranslationEngine

log = logging.getLogger(__name__)


class OpenAILLMBackend(LLMBackend):
    """Backend that calls an OpenAI-compatible Chat Completions API.

    Wraps the existing ``OpenAILLMClient`` and returns strongly typed
    ``ChatResponse`` subclasses.  Automatically translates non-OpenAI
    requests to Chat Completions format via ``ChatRequestTranslationEngine``.

    Optional :class:`LLMBackendTuning` applies two per-request
    transformations before the upstream call:

    * ``max_output_tokens`` — injected as ``body["max_tokens"]`` only
      when the client's body carries neither ``max_tokens`` nor
      ``max_completion_tokens``.  Never overrides a client-supplied
      cap.
    * ``reasoning_effort`` — written to ``body["reasoning_effort"]``
      for :attr:`ReasoningEffort.LOW` / :attr:`ReasoningEffort.MEDIUM`
      / :attr:`ReasoningEffort.HIGH`; stripped for
      :attr:`ReasoningEffort.DISABLED`; left alone when the tuning
      field is ``None`` (passthrough).  :attr:`ReasoningEffort.XHIGH`
      and :attr:`ReasoningEffort.MAX` are Anthropic-only — passing
      them on the tuning raises :class:`ValueError` at construction
      time so the misconfiguration surfaces before any traffic flows.

    Open-source models served behind this backend: servers that honor
    ``reasoning_effort`` pick it up natively; servers that ignore it
    drop it silently.  Servers that need a non-standard reasoning
    field (e.g. Qwen3's ``extra_body.chat_template_kwargs.enable_thinking``)
    should use ``tuning.reasoning_effort=None`` and the caller sets
    the custom field directly on the request body.
    """

    def __init__(
        self,
        client: OpenAILLMClient,
        tuning: LLMBackendTuning | None = None,
    ) -> None:
        effective_tuning = tuning or LLMBackendTuning()
        effort = effective_tuning.reasoning_effort
        if effort is not None and effort in OPENAI_UNSUPPORTED_REASONING_EFFORTS:
            # Fail fast — XHIGH / MAX are Anthropic-only.  Raising
            # here means callers see the misconfiguration at
            # construction (recipe wiring / test setup) instead of at
            # first request.
            raise ValueError(
                f"OpenAILLMBackend does not support "
                f"reasoning_effort={effort.value!r}.  XHIGH and MAX are "
                "Anthropic-only levels — use ReasoningEffort.HIGH as the "
                "ceiling, move this tier to BackendFormat.ANTHROPIC, or "
                "set reasoning_effort=None and write the custom field "
                "directly on the request body."
            )
        self._client = client
        self._tuning = effective_tuning

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        normalized = ChatRequestTranslationEngine.to_any_of(
            request, self.supported_request_types,
        )
        assert isinstance(normalized, OpenAIChatRequest)  # noqa: S101
        openai_request = normalized

        # Copy before mutation so we never modify the caller's request.
        # Mirrors what ``AnthropicNativeLLMBackend.call`` already does.
        # ``body`` values are heterogeneous (str / int / list / dict /
        # …) so ``object`` is the best narrow type the codebase's
        # ``disallow_any_explicit`` rule allows.
        body: dict[str, object] = dict(openai_request.body)
        self._apply_tuning(body)
        self._ensure_stream_usage(body)

        model = body.get("model", "<unknown>")
        ctx.metadata["_proxy_actual_model"] = model
        log.debug(
            "OpenAILLMBackend: model=%s, stream=%s",
            model, body.get("stream"),
        )

        result = await self._client.acompletion(**body)

        if isinstance(result, AsyncStream):
            return StreamingChatResponse(ResponseStream(result))
        return CompletionChatResponse(result)

    # ------------------------------------------------------------------
    # Tuning application (private)
    # ------------------------------------------------------------------

    def _apply_tuning(self, body: dict[str, object]) -> None:
        """Apply :class:`LLMBackendTuning` to the outgoing body in-place.

        Kept as a private method (not a free function) so the backend
        can log the transformations against its logger and so
        subclasses could override if they wanted format-specific
        behaviour beyond what the tuning dataclass captures.
        """
        # --- max_output_tokens: only inject when client omitted both
        # ``max_tokens`` and ``max_completion_tokens`` ---
        if self._tuning.max_output_tokens is not None:
            if "max_tokens" not in body and "max_completion_tokens" not in body:
                body["max_tokens"] = self._tuning.max_output_tokens
                log.debug(
                    "OpenAILLMBackend: injected max_tokens=%d (tuning fallback)",
                    self._tuning.max_output_tokens,
                )

        # --- reasoning_effort: translate enum to wire field ---
        effort = self._tuning.reasoning_effort
        if effort is None:
            return  # passthrough — leave body["reasoning_effort"] alone
        if effort is ReasoningEffort.DISABLED:
            removed = body.pop("reasoning_effort", None)
            if removed is not None:
                log.debug(
                    "OpenAILLMBackend: stripped reasoning_effort=%r "
                    "(tuning=DISABLED)", removed,
                )
            return
        # LOW / MEDIUM / HIGH
        body["reasoning_effort"] = effort.value
        log.debug(
            "OpenAILLMBackend: set reasoning_effort=%r (tuning)",
            effort.value,
        )

    # ------------------------------------------------------------------
    # Streaming usage opt-in (private)
    # ------------------------------------------------------------------

    def _ensure_stream_usage(self, body: dict[str, object]) -> None:
        """Opt the outgoing streaming request into usage reporting.

        OpenAI Chat Completions streaming emits ``usage`` on the final
        chunk only when the caller sets
        ``stream_options.include_usage=True``.  Without this,
        downstream Responses API translation
        (:func:`stream_chat_to_responses_sse`) never receives a
        usage-bearing chunk and reports ``{input,output,total}_tokens=0``
        — surfaces in OpenAI Codex CLI as ``tokens used: 0``.

        We opt in by default but respect an explicit caller opt-out
        (``include_usage=False`` on the client-supplied
        ``stream_options``).  Non-streaming requests are left alone —
        usage always comes back on the response body there.

        The ``{"include_usage": True, **existing}`` merge order lets
        the caller's value win on key collision; if they didn't set
        ``include_usage`` at all, our ``True`` default applies.
        """
        if not body.get("stream"):
            return
        existing = body.get("stream_options")
        if isinstance(existing, dict):
            # Mutate in place — ``existing`` is the same reference
            # ``body["stream_options"]`` points at.  ``setdefault``
            # leaves a caller-supplied ``include_usage`` untouched.
            existing.setdefault("include_usage", True)
        else:
            body["stream_options"] = {"include_usage": True}
