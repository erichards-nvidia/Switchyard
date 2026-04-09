"""
nemo_switchyard.v2 — Typed chain architecture.

Phase 1: Core types (ChatRequest, ChatResponse, ResponseStream)
Phase 2: ABCs (Forward, Backend, Backward, Router)
Phase 3: Error hierarchy (SwitchyardError + is_retriable)
Phase 4: Chain executor with timeouts/retries
Phase 5: SwitchyardBuilder
"""

from nemo_switchyard.v2.core.errors import (
    ConfigError,
    MiddlewareError,
    ProviderError,
    RetriesExhausted,
    RoutingError,
    StreamError,
    SwitchyardError,
    TimeoutError,
    TranslationError,
    ValidationError,
    is_retriable,
)
from nemo_switchyard.v2.core.middleware import (
    Backend,
    Backward,
    Forward,
    Router,
)
from nemo_switchyard.v2.core.types import (
    ChainContext,
    ChatRequest,
    ChatResponse,
    ClientInfo,
    ModelList,
    ResponseStream,
    RouteDecision,
)

__all__ = [
    "Backend",
    "Backward",
    "ChainContext",
    "ChatRequest",
    "ChatResponse",
    "ClientInfo",
    "ConfigError",
    "Forward",
    "MiddlewareError",
    "ModelList",
    "ProviderError",
    "ResponseStream",
    "RetriesExhausted",
    "RouteDecision",
    "Router",
    "RoutingError",
    "StreamError",
    "SwitchyardError",
    "TimeoutError",
    "TranslationError",
    "ValidationError",
    "is_retriable",
]
