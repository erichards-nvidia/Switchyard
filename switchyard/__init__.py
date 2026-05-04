# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""
NemoSwitchyard V2 Foundation - Typed LLM routing and orchestration.

This library provides a composable, type-safe foundation for routing
requests across multiple LLM backends with intelligent tier selection,
format translation, and extensible middleware.
"""

from typing import Any

from switchyard.lib.backends import (
    EndpointHealthStatus,
    HealthPoller,
    LatencyServiceLLMBackend,
    LLMBackendTuning,
    OpenAILLMBackend,
    ReasoningEffort,
)
from switchyard.lib.backends.routellm_llm_backend import (
    CTX_ROUTELLM_TIER,
    RouteLLMLLMBackend,
)
from switchyard.lib.chat_request import (
    AnthropicChatRequest,
    ChatRequest,
    ChatRequestType,
    OpenAIChatRequest,
    ResponsesChatRequest,
)
from switchyard.lib.chat_response import (
    AnthropicChatResponse,
    AnthropicResponseStream,
    AnthropicStreamingChatResponse,
    AnyResponseStream,
    ChatResponse,
    ChatResponseType,
    CompletionChatResponse,
    ResponsesApiChatResponse,
    ResponsesApiStream,
    ResponsesApiStreamingChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from switchyard.lib.config import (
    LatencyServiceBackendConfig,
    LatencyServiceEndpoint,
)
from switchyard.lib.factories.intake_sink import (
    IntakeSinkConfig,
    IntakeSinkFactory,
)
from switchyard.lib.factories.passthrough import (
    PassthroughConfig,
    PassthroughFactory,
)
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    BackendTier,
    RandomRoutingConfig,
    RandomRoutingPresets,
)
from switchyard.lib.factories.routellm import (
    RouteLLMConfig,
    RouteLLMFactory,
)
from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.processors import (
    IntakePayloadBuilder,
    IntakeRequestProcessor,
    IntakeResponseProcessor,
)
from switchyard.lib.processors.routellm_request_processor import (
    RouteLLMRequestProcessor,
)
from switchyard.lib.recipes import SwitchyardV2Recipes
from switchyard.lib.registry import (
    MiddlewareFactory,
    lookup,
    register,
    registered_names,
    unregister,
)
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.resource_cache import ResourceCache
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
)
from switchyard.lib.switchyard import SwitchyardV2
from switchyard.lib.translation import (
    ChatRequestTranslationEngine,
    ChatResponseTranslationEngine,
)
from switchyard.lib.translators import DefaultResponseTranslator

__all__ = [
    # ChatRequest types
    "ChatRequest",
    "ChatRequestType",
    "OpenAIChatRequest",
    "ResponsesChatRequest",
    "AnthropicChatRequest",
    # Chain infrastructure
    "SwitchyardV2",
    "SwitchyardV2Recipes",
    "RequestProcessor",
    "LLMBackend",
    "LLMBackendTuning",
    "ReasoningEffort",
    "RequestPipeline",
    "ResourceCache",
    "ResponseProcessor",
    "ResponsePipeline",
    "ResponseTranslator",
    "OpenAILLMBackend",
    "DefaultResponseTranslator",
    "SwitchyardV2OpenAIChatEndpoint",
    "SwitchyardV2AnthropicMessagesEndpoint",
    "SwitchyardV2ResponsesEndpoint",
    "build_switchyard_v2_app",
    # Middleware factory registry
    "MiddlewareBundle",
    "MiddlewareFactory",
    "MiddlewareRegistry",
    "PassthroughConfig",
    "PassthroughFactory",
    "lookup",
    "register",
    "registered_names",
    "unregister",
    # Latency Service usage case
    "EndpointHealthStatus",
    "HealthPoller",
    "LatencyServiceBackendConfig",
    "LatencyServiceEndpoint",
    "LatencyServiceLLMBackend",
    "IntakePayloadBuilder",
    "IntakeRequestProcessor",
    "IntakeResponseProcessor",
    "IntakeSinkConfig",
    "IntakeSinkFactory",
    # Random Routing usage case
    "BackendFormat",
    "RandomRoutingConfig",
    "RandomRoutingLLMBackend",
    "RandomRoutingPresets",
    "BackendTier",
    # RouteLLM
    "CTX_ROUTELLM_TIER",
    "RouteLLMConfig",
    "RouteLLMFactory",
    "RouteLLMLLMBackend",
    "RouteLLMRequestProcessor",
    # Translation engines
    "ChatRequestTranslationEngine",
    "ChatResponseTranslationEngine",
    # ChatResponse types
    "ChatResponse",
    "ChatResponseType",
    "CompletionChatResponse",
    "StreamingChatResponse",
    "ResponsesApiChatResponse",
    "ResponsesApiStreamingChatResponse",
    "AnthropicChatResponse",
    "AnthropicStreamingChatResponse",
    "ResponseStream",
    "ResponsesApiStream",
    "AnthropicResponseStream",
    "AnyResponseStream",
]


def __getattr__(name: str) -> Any:
    """Lazy load HTTP endpoint classes and app factory that require fastapi."""
    if name == "SwitchyardV2AnthropicMessagesEndpoint":
        from switchyard.lib.endpoints.anthropic_messages_endpoint import (
            SwitchyardV2AnthropicMessagesEndpoint,
        )
        return SwitchyardV2AnthropicMessagesEndpoint
    elif name == "SwitchyardV2OpenAIChatEndpoint":
        from switchyard.lib.endpoints.openai_chat_endpoint import (
            SwitchyardV2OpenAIChatEndpoint,
        )
        return SwitchyardV2OpenAIChatEndpoint
    elif name == "SwitchyardV2ResponsesEndpoint":
        from switchyard.lib.endpoints.responses_endpoint import (
            SwitchyardV2ResponsesEndpoint,
        )
        return SwitchyardV2ResponsesEndpoint
    elif name == "build_switchyard_v2_app":
        from switchyard.server.switchyard_v2_app import (
            build_switchyard_v2_app,
        )
        return build_switchyard_v2_app
    elif name == "IntakePayloadBuilder":
        from switchyard.lib.processors.intake_payload_builder import IntakePayloadBuilder
        return IntakePayloadBuilder
    elif name == "IntakeRequestProcessor":
        from switchyard.lib.processors.intake_request_processor import IntakeRequestProcessor
        return IntakeRequestProcessor
    elif name == "IntakeResponseProcessor":
        from switchyard.lib.processors.intake_response_processor import IntakeResponseProcessor
        return IntakeResponseProcessor
    elif name == "IntakeSinkConfig":
        from switchyard.lib.factories.intake_sink.intake_sink_config import IntakeSinkConfig
        return IntakeSinkConfig
    elif name == "RandomRoutingLLMBackend":
        from switchyard.lib.backends.random_routing_llm_backend import RandomRoutingLLMBackend
        return RandomRoutingLLMBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "1.0.0"
