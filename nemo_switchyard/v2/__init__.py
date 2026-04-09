"""
nemo_switchyard.v2 — Typed chain architecture.

Phase 1: Core types (ChatRequest, ChatResponse, ResponseStream)
Phase 2: ABCs (ForwardMiddleware, BackendMiddleware, BackwardMiddleware)
Phase 3: Error hierarchy
Phase 4: Chain executor with timeouts/retries
Phase 5: SwitchyardBuilder
"""

from nemo_switchyard.v2.core.types import ChatRequest, ChatResponse, ResponseStream

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "ResponseStream",
]
