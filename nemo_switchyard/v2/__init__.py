"""
nemo_switchyard.v2 — Typed chain architecture.

Phase 1: Core types (ChatRequest, ChatResponse, ResponseStream)
Phase 2: ABCs (RequestProcessor, LLMBackend, ResponseTranslator, ResponseProcessor, Router)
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
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
    Router,
)
from nemo_switchyard.v2.core.types import (
    ChainContext,
    ChatRequest,
    ChatResponse,
    ClientInfo,
    InboundFormat,
    ModelList,
    ResponseStream,
    RouteDecision,
)

__all__ = [
    "ChainContext",
    "ChatRequest",
    "ChatResponse",
    "ClientInfo",
    "ConfigError",
    "InboundFormat",
    "LLMBackend",
    "MiddlewareError",
    "ModelList",
    "ProviderError",
    "RequestProcessor",
    "ResponseProcessor",
    "ResponseStream",
    "ResponseTranslator",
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
