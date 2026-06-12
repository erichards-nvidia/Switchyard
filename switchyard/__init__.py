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
    AnthropicNativeBackend,
    EndpointHealth,
    EndpointHealthStatus,
    HealthPoller,
    LatencyServiceLLMBackend,
    NoOpLLMBackend,
    OpenAiNativeBackend,
)
from switchyard.lib.chat_request import (
    AnthropicChatRequest,
    OpenAIChatRequest,
    ResponsesChatRequest,
)
from switchyard.lib.chat_response import (
    AnthropicChatResponse,
    AnthropicResponseStream,
    AnthropicStreamingChatResponse,
    AnyResponseStream,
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
from switchyard.lib.factories.deterministic_routing import (
    DeterministicRoutingConfig,
    DeterministicRoutingFactory,
    DeterministicRoutingPresets,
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
from switchyard.lib.factories.plan_execute import (
    PlanExecuteConfig,
    PlanExecuteFactory,
    PlanExecutePresets,
)
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    LlmTarget,
    RandomRoutingConfig,
    RandomRoutingPresets,
)
from switchyard.lib.factories.routellm import (
    RouteLLMConfig,
    RouteLLMFactory,
)
from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.processors.routellm_request_processor import (
    CTX_ROUTELLM_TIER,
    RouteLLMRequestProcessor,
)
from switchyard.lib.profiles import (
    Profile,
    ProfileConfig,
    ProfileConfigError,
    ProfileHooks,
    ProfileInput,
    ProfileRunner,
    build_profile,
    profile_config,
    profile_config_type,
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
)
from switchyard.lib.switchyard import Switchyard
from switchyard_rust.components import RandomRoutingProcessorConfig
from switchyard_rust.core import (
    ChatRequest,
    ChatRequestType,
    ChatResponse,
    ChatResponseType,
)
from switchyard_rust.translation import TranslationEngine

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
    "AnthropicChatRequest",
    "ChatRequest",
    "ChatRequestType",
    "OpenAIChatRequest",
    "ResponsesChatRequest",
    # Chain infrastructure
    "Switchyard",
    "SwitchyardRecipes",
    "RequestProcessor",
    "LLMBackend",
    "RequestPipeline",
    "ResourceCache",
    "ResponseProcessor",
    "ResponsePipeline",
    "Profile",
    "ProfileConfig",
    "ProfileConfigError",
    "ProfileHooks",
    "ProfileInput",
    "ProfileRunner",
    "build_profile",
    "profile_config",
    "profile_config_type",
    "AnthropicNativeBackend",
    "NoOpLLMBackend",
    "OpenAiNativeBackend",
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
    "RandomRoutingProcessorConfig",
    "RandomRoutingPresets",
    "LlmTarget",
    # Deterministic (LLM-classifier) routing usage case
    "DeterministicRoutingConfig",
    "DeterministicRoutingFactory",
    "DeterministicRoutingPresets",
    # Plan-execute (strong planner + weak executor) usage case
    "PlanExecuteConfig",
    "PlanExecuteFactory",
    "PlanExecutePresets",
    # RouteLLM
    "CTX_ROUTELLM_TIER",
    "RouteLLMConfig",
    "RouteLLMFactory",
    "RouteLLMRequestProcessor",
    # Translation engine
    "TranslationEngine",
    # ChatResponse types
    "AnthropicChatResponse",
    "ChatResponse",
    "ChatResponseType",
    "CompletionChatResponse",
    "StreamingChatResponse",
    "ResponsesApiChatResponse",
    "ResponsesApiStreamingChatResponse",
    "AnthropicStreamingChatResponse",
    "ResponseStream",
    "ResponsesApiStream",
    "AnthropicResponseStream",
    "AnyResponseStream",
]

__version__ = "0.1.0"
