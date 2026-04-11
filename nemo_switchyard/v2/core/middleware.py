"""
Abstract base classes for the v2 chain architecture.

Four roles, four ABCs:
- RequestProcessor: pre-processes requests before the backend call.
- LLMBackend: makes the actual LLM call. Exactly one per chain.
- ResponseTranslator: translates raw backend output for downstream consumption.
- ResponseProcessor: post-processes responses after the backend call.

Router extends RequestProcessor for middlewares that make routing decisions
and support dry-run routing via ``route()``.

The chain executor enforces the shape:
[RequestProcessor*] → LLMBackend → ResponseTranslator → [ResponseProcessor*].

All methods are async-only. If you need sync, use ``asyncio.run()``.

Each ABC wraps the user-implemented method in a safe executor that
catches non-SwitchyardError exceptions and wraps them in
``MiddlewareError`` with the class name and stage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from nemo_switchyard.v2.core.errors import (
    MiddlewareError,
    SwitchyardError,
)
from nemo_switchyard.v2.core.errors import (
    is_retriable as _default_is_retriable,
)
from nemo_switchyard.v2.core.types import (
    ChainContext,
    ChatRequest,
    ChatResponse,
    ClientInfo,
    ModelList,
    RouteDecision,
)


class RequestProcessor(ABC):
    """Pre-processes requests before the backend call.

    Receives a ``ChatRequest``, transforms it (routing decisions, translation,
    buffering, validation), and returns a ``ChatRequest``.
    """

    @abstractmethod
    async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
        """Transform the request. Must return a ``ChatRequest``."""
        ...

    async def safe_process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
        """Call ``process()`` with automatic error wrapping.

        SwitchyardErrors pass through. All other exceptions are wrapped
        in ``MiddlewareError`` with the class name and stage.
        """
        try:
            return await self.process(ctx, request)
        except SwitchyardError:
            raise
        except Exception as e:
            raise MiddlewareError("request_processor", type(self).__name__, e) from e

    def is_ready(self) -> bool:
        """Whether this middleware is ready to handle requests.

        Override if initialization is required before serving traffic
        (e.g. loading a classifier model). Default is ``True``.
        """
        return True


class Router(RequestProcessor):
    """A request processor that makes routing decisions.

    Subclass this instead of ``RequestProcessor`` when the middleware picks
    which model or endpoint to use. Implementors only need to provide
    ``route()`` — ``process()`` is handled: it calls ``route()``, stashes
    the decision on ``ctx.route_decision``, and updates ``request.model``.

    ``route()`` is also callable standalone for dry-run routing
    (e.g. the ``/v1/routing/route`` endpoint).
    """

    async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
        """Route the request: call ``route()``, update model, stash decision."""
        decision = await self.route(ctx, request)
        ctx.route_decision = decision
        request.model = decision.routed_model
        return request

    @abstractmethod
    async def route(
        self, ctx: ChainContext, request: ChatRequest
    ) -> RouteDecision:
        """Return a routing decision. Must return a ``RouteDecision``."""
        ...


class LLMBackend(ABC):
    """Makes the actual LLM call. Exactly one per chain.

    Receives a ``ChatRequest`` and returns a raw result (``Any``). The
    ``ResponseTranslator`` normalizes the raw output for downstream
    ``ResponseProcessor`` consumption. The chain executor owns retries
    and timeouts around this call.
    """

    @abstractmethod
    async def call(self, ctx: ChainContext, request: ChatRequest) -> Any:
        """Execute the LLM call. Returns the raw SDK result."""
        ...

    async def safe_call(self, ctx: ChainContext, request: ChatRequest) -> Any:
        """Call ``call()`` with automatic error wrapping.

        SwitchyardErrors pass through. All other exceptions are wrapped
        in ``MiddlewareError`` with the class name and stage.
        """
        try:
            return await self.call(ctx, request)
        except SwitchyardError:
            raise
        except Exception as e:
            raise MiddlewareError("llm_backend", type(self).__name__, e) from e

    async def alist_models(self) -> ModelList | None:
        """Return model information from this backend.

        Override in backends that can enumerate available models.
        Default returns ``None``.
        """
        return None

    def get_client_info(self) -> list[ClientInfo]:
        """Return information about LLM clients used by this backend.

        Override in backends that own LLM client instances.
        Default returns an empty list.
        """
        return []

    def is_retriable(self, exc: Exception) -> bool:
        """Whether a failed call should be retried.

        The chain executor calls this after each failed ``call()``. Override
        to customize retry behavior — e.g. retry on 422 for a specific
        provider, or never retry regardless of status code.

        Default delegates to the global ``is_retriable()`` heuristic.
        """
        return _default_is_retriable(exc)

    def is_ready(self) -> bool:
        """Whether this backend is ready to handle requests.

        Override if initialization is required before serving traffic
        (e.g. connecting to a backend). Default is ``True``.
        """
        return True


class ResponseTranslator(ABC):
    """Translates raw backend output for downstream consumption.

    Bridges the ``LLMBackend`` return with the ``ResponseProcessor`` chain.
    Swap translators when swapping backends.

    The default ``OpenAIResponseTranslator`` handles the common case
    (``ChatCompletion`` / ``AsyncStream`` → ``ChatResponse``). Custom
    backends pair with custom translators.
    """

    @abstractmethod
    async def translate(self, ctx: ChainContext, raw: Any) -> Any:
        """Translate raw backend output. Return type is unconstrained."""
        ...

    async def safe_translate(self, ctx: ChainContext, raw: Any) -> Any:
        """Call ``translate()`` with automatic error wrapping.

        SwitchyardErrors pass through. All other exceptions are wrapped
        in ``MiddlewareError`` with the class name and stage.
        """
        try:
            return await self.translate(ctx, raw)
        except SwitchyardError:
            raise
        except Exception as e:
            raise MiddlewareError("response_translator", type(self).__name__, e) from e

    def is_ready(self) -> bool:
        """Whether this translator is ready to handle responses.

        Override if initialization is required before serving traffic.
        Default is ``True``.
        """
        return True


class ResponseProcessor(ABC):
    """Post-processes responses after the backend call.

    Receives a ``ChatResponse``, transforms it (logging, stats, translation),
    and returns a ``ChatResponse``.
    """

    @abstractmethod
    async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
        """Transform the response. Must return a ``ChatResponse``."""
        ...

    async def safe_process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
        """Call ``process()`` with automatic error wrapping.

        SwitchyardErrors pass through. All other exceptions are wrapped
        in ``MiddlewareError`` with the class name and stage.
        """
        try:
            return await self.process(ctx, response)
        except SwitchyardError:
            raise
        except Exception as e:
            raise MiddlewareError("response_processor", type(self).__name__, e) from e

    def is_ready(self) -> bool:
        """Whether this middleware is ready to handle requests.

        Override if initialization is required before serving traffic.
        Default is ``True``.
        """
        return True
