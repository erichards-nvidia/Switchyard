"""
Abstract base classes for the v2 chain architecture.

Three roles, three ABCs:
- Forward: pre-processes requests before the backend call.
- Backend: makes the actual LLM call. Exactly one per chain.
- Backward: post-processes responses after the backend call.

Router extends Forward for middlewares that make routing decisions
and support dry-run routing via ``route()``.

The chain executor enforces the shape: [Forward*] → Backend → [Backward*].

All methods are async-only. If you need sync, use ``asyncio.run()``.

Each ABC wraps the user-implemented method in a safe executor that
catches non-SwitchyardError exceptions and wraps them in
``MiddlewareError`` with the class name and stage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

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


class Forward(ABC):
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
            raise MiddlewareError("forward", type(self).__name__, e) from e

    def is_ready(self) -> bool:
        """Whether this middleware is ready to handle requests.

        Override if initialization is required before serving traffic
        (e.g. loading a classifier model). Default is ``True``.
        """
        return True


class Router(Forward):
    """A forward middleware that makes routing decisions.

    Subclass this instead of ``Forward`` when the middleware picks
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


class Backend(ABC):
    """Makes the actual LLM call. Exactly one per chain.

    Receives a ``ChatRequest`` and returns a ``ChatResponse``. The chain
    executor owns retries and timeouts around this call.
    """

    @abstractmethod
    async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
        """Execute the LLM call. Must return a ``ChatResponse``."""
        ...

    async def safe_call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
        """Call ``call()`` with automatic error wrapping.

        SwitchyardErrors pass through. All other exceptions are wrapped
        in ``MiddlewareError`` with the class name and stage.
        """
        try:
            return await self.call(ctx, request)
        except SwitchyardError:
            raise
        except Exception as e:
            raise MiddlewareError("backend", type(self).__name__, e) from e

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


class Backward(ABC):
    """Post-processes responses after the backend call.

    Receives a ``ChatResponse``, transforms it (logging, stats, translation),
    and returns a ``ChatResponse``. For streaming responses, use
    ``response.stream.tap()`` to observe or ``response.stream.map()`` to
    transform — do not consume the stream.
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
            raise MiddlewareError("backward", type(self).__name__, e) from e

    def is_ready(self) -> bool:
        """Whether this middleware is ready to handle requests.

        Override if initialization is required before serving traffic.
        Default is ``True``.
        """
        return True
