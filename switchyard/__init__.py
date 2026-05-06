# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Switchyard - Typed LLM routing and orchestration.

This library provides a composable, type-safe foundation for routing
requests across multiple LLM backends with intelligent tier selection,
format translation, and extensible middleware.
"""

from typing import TYPE_CHECKING, Any

from switchyard.lib.backends import (
    EndpointHealth,
    EndpointHealthStatus,
    HealthPoller,
    LatencyServiceLLMBackend,
    LLMBackendTuning,
    NoOpLLMBackend,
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
    IntakePayloadBuilder,
    IntakeRequestProcessor,
    IntakeResponseProcessor,
    IntakeSinkConfig,
    IntakeSinkFactory,
)
from switchyard.lib.factories.oss_router import (
    OSSRouterConfig,
    OSSRouterFactory,
    OSSRouterTier,
)
from switchyard.lib.factories.passthrough import (
    PassthroughConfig,
    PassthroughFactory,
)
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    BackendTier,
    RandomRoutingConfig,
    RandomRoutingLLMBackend,
    RandomRoutingPresets,
)
from switchyard.lib.factories.routellm import (
    RouteLLMConfig,
    RouteLLMFactory,
)
from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.processors.routellm_request_processor import (
    RouteLLMRequestProcessor,
)
from switchyard.lib.recipes import SwitchyardRecipes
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
from switchyard.lib.switchyard import Switchyard
from switchyard.lib.translation import (
    ChatRequestTranslationEngine,
    ChatResponseTranslationEngine,
)
from switchyard.lib.translators import DefaultResponseTranslator

if TYPE_CHECKING:
    from switchyard.lib.endpoints.anthropic_messages_endpoint import (
        AnthropicMessagesEndpoint,
    )
    from switchyard.lib.endpoints.models_endpoint import ModelsEndpoint
    from switchyard.lib.endpoints.openai_chat_endpoint import (
        OpenAIChatEndpoint,
    )
    from switchyard.lib.endpoints.responses_endpoint import ResponsesEndpoint
    from switchyard.server.switchyard_app import build_switchyard_app


def __getattr__(name: str) -> Any:
    """Lazy-load optional server exports that require the ``server`` extra."""
    if name == "OpenAIChatEndpoint":
        from switchyard.lib.endpoints.openai_chat_endpoint import (
            OpenAIChatEndpoint,
        )

        return OpenAIChatEndpoint
    if name == "AnthropicMessagesEndpoint":
        from switchyard.lib.endpoints.anthropic_messages_endpoint import (
            AnthropicMessagesEndpoint,
        )

        return AnthropicMessagesEndpoint
    if name == "ResponsesEndpoint":
        from switchyard.lib.endpoints.responses_endpoint import ResponsesEndpoint

        return ResponsesEndpoint
    if name == "ModelsEndpoint":
        from switchyard.lib.endpoints.models_endpoint import ModelsEndpoint

        return ModelsEndpoint
    if name == "build_switchyard_app":
        from switchyard.server.switchyard_app import build_switchyard_app

        return build_switchyard_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # ChatRequest types
    "ChatRequest",
    "ChatRequestType",
    "OpenAIChatRequest",
    "ResponsesChatRequest",
    "AnthropicChatRequest",
    # Chain infrastructure
    "Switchyard",
    "SwitchyardRecipes",
    "RequestProcessor",
    "LLMBackend",
    "LLMBackendTuning",
    "ReasoningEffort",
    "RequestPipeline",
    "ResourceCache",
    "ResponseProcessor",
    "ResponsePipeline",
    "ResponseTranslator",
    "NoOpLLMBackend",
    "OpenAILLMBackend",
    "DefaultResponseTranslator",
    "OpenAIChatEndpoint",
    "AnthropicMessagesEndpoint",
    "ResponsesEndpoint",
    "ModelsEndpoint",
    "build_switchyard_app",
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
    "EndpointHealth",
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
    # OSS Router (external-process plugin)
    "OSSRouterConfig",
    "OSSRouterFactory",
    "OSSRouterTier",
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

__version__ = "0.1.0"
