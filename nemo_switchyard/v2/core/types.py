"""
Typed containers for the v2 chain architecture.

These replace the `Any` in/`Any` out pattern from v1. Forwards receive and
return `ChatRequest`. Backends receive `ChatRequest` and return `ChatResponse`.
Backwards receive and return `ChatResponse`.

Design notes:
- The chain always operates in chat completions format. Translation between
  wire formats (Anthropic, Responses API, legacy Completions) happens at
  two boundaries: server endpoints (inbound/outbound) and backend internals
  (provider-specific API calls). The chain never sees non-OpenAI types.
- `ChatRequest.body` is `dict[str, object]` (not fully typed Pydantic model)
  because the OpenAI SDK already validates on the way out. A validation
  ForwardMiddleware can set `request.validated = True` for downstream trust.
- `ChatResponse` uses a discriminated union via `body` vs `stream` presence.
  Exactly one is set; the other is None.
- `ResponseStream` is a plain class (not Pydantic) because it's mutable by
  design — taps and maps accumulate over time, which fights validation-on-
  construction.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from openai.pagination import AsyncPage
from openai.types import Model
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import BaseModel, ConfigDict, model_validator

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RouteDecision — returned by RouteMiddleware.aroute_only()
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ChainContext:
    """Typed per-request state shared across the chain.

    Replaces the untyped ``ProxyContext.metadata: dict[str, Any]``.
    Each field is ``None`` until the responsible middleware sets it.
    """

    original_request: ChatRequest | None = None
    """Snapshot of the request before any forwards mutated it.
    Set by RequestBuffer (or equivalent forward)."""

    route_decision: RouteDecision | None = None
    """Routing decision, if a Router ran."""


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """The outcome of a routing decision.

    Only ``routed_model`` is universal. Everything else is router-specific
    and goes in ``extras``.
    """

    routed_model: str
    """The model selected by the router."""

    extras: dict[str, object] | None = None
    """Router-specific metadata (tier, scores, thresholds, timing, etc.)."""


# ---------------------------------------------------------------------------
# ClientInfo — returned by BackendMiddleware.get_client_info()
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClientInfo:
    """Description of an LLM client used by a backend."""

    client_type: str
    """Client type (e.g. "openai", "anthropic", "litellm")."""

    base_url: str
    """Base URL of the LLM API."""

    model: str
    """Model name, or "<routed>" / "<from request>" if dynamic."""


# ---------------------------------------------------------------------------
# ModelList — returned by BackendMiddleware.alist_models()
# ---------------------------------------------------------------------------

ModelList = AsyncPage[Model]
"""Type alias for the paginated model listing from the OpenAI SDK."""


# ---------------------------------------------------------------------------
# ChatRequest
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):  # type: ignore[explicit-any]
    """Typed wrapper for the request flowing through the forward chain.

    Every ForwardMiddleware receives this, transforms it, and returns it.
    The BackendMiddleware receives the final version and produces a ChatResponse.
    """

    model_config = ConfigDict(frozen=False)

    body: dict[str, object]
    """Raw JSON body passed to the OpenAI SDK. Always chat completions format."""

    model: str
    """Extracted for routing convenience. Authoritative — overrides body["model"]."""

    stream: bool = False
    """Whether the client requested streaming."""


    @staticmethod
    def from_dict(body: dict[str, object]) -> ChatRequest:
        """Construct from a raw request body, extracting common fields."""
        model = body.get("model", "")
        if not isinstance(model, str):
            model = str(model)
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            stream = bool(stream)
        return ChatRequest(body=body, model=model, stream=stream)


# ---------------------------------------------------------------------------
# ResponseStream
# ---------------------------------------------------------------------------


class ResponseStream:
    """Wraps an async chunk iterator with composable taps and transforms.

    Backward middlewares don't consume the stream directly. They register
    taps (observe chunks) or maps (transform chunks). The stream is consumed
    once, at the server layer, and all registered callbacks fire in order.

    Example::

        # A logging backward taps to observe:
        response.stream.tap(self._log_chunk)

        # A translation backward maps to transform:
        response.stream.map(self._translate_chunk)
    """

    __slots__ = ("_source", "_taps", "_maps", "_consumed")

    def __init__(self, source: AsyncIterator[ChatCompletionChunk]) -> None:
        self._source = source
        self._taps: list[Callable[[ChatCompletionChunk], Awaitable[None]]] = []
        self._maps: list[
            Callable[[ChatCompletionChunk], Awaitable[ChatCompletionChunk]]
        ] = []
        self._consumed = False

    def tap(
        self, callback: Callable[[ChatCompletionChunk], Awaitable[None]]
    ) -> ResponseStream:
        """Register a callback that observes every chunk (logging, metrics).

        Taps fire before maps. Taps see the original chunk; maps see the
        output of prior maps. This means logging taps always see the
        untransformed data.
        """
        self._taps.append(callback)
        return self

    def map(
        self, fn: Callable[[ChatCompletionChunk], Awaitable[ChatCompletionChunk]]
    ) -> ResponseStream:
        """Register a transform applied to every chunk (translation, filtering).

        Maps compose left-to-right: the output of map N is the input to map N+1.
        """
        self._maps.append(fn)
        return self

    async def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        """Consume the stream, firing all taps and maps per chunk.

        The stream can only be consumed once. Attempting to iterate a second
        time raises RuntimeError.
        """
        if self._consumed:
            raise RuntimeError("ResponseStream has already been consumed")
        self._consumed = True

        failed_taps: set[int] = set()

        async for chunk in self._source:
            for i, tap_fn in enumerate(self._taps):
                if i in failed_taps:
                    continue
                try:
                    await tap_fn(chunk)
                except Exception:
                    failed_taps.add(i)
                    log.exception("ResponseStream tap failed, quarantining")

            for map_fn in self._maps:
                chunk = await map_fn(chunk)

            yield chunk


# ---------------------------------------------------------------------------
# ChatResponse
# ---------------------------------------------------------------------------


class ChatResponse(BaseModel):  # type: ignore[explicit-any]
    """Typed wrapper for the response flowing through the backward chain.

    Exactly one of ``body`` or ``stream`` is set:
    - Non-streaming: ``body`` is a ``ChatCompletion``, ``stream`` is None.
    - Streaming: ``stream`` is a ``ResponseStream``, ``body`` is None.

    Use ``is_streaming`` to check which variant you have.
    """

    model_config = ConfigDict(frozen=False, arbitrary_types_allowed=True)

    body: ChatCompletion | None = None
    """Non-streaming response. Set when ``is_streaming`` is False."""

    stream: ResponseStream | None = None
    """Streaming response. Set when ``is_streaming`` is True."""

    @property
    def is_streaming(self) -> bool:
        """True if this is a streaming response."""
        return self.stream is not None

    @model_validator(mode="after")
    def _exactly_one_variant(self) -> ChatResponse:
        if self.body is not None and self.stream is not None:
            raise ValueError("ChatResponse cannot have both body and stream set")
        if self.body is None and self.stream is None:
            raise ValueError("ChatResponse must have either body or stream set")
        return self

    @staticmethod
    def from_completion(completion: ChatCompletion) -> ChatResponse:
        """Wrap a non-streaming ChatCompletion."""
        return ChatResponse(body=completion)

    @staticmethod
    def from_stream(source: AsyncIterator[ChatCompletionChunk]) -> ChatResponse:
        """Wrap an async chunk iterator as a streaming response."""
        return ChatResponse(stream=ResponseStream(source))
