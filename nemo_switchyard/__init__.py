"""
NemoSwitchyard - A chainable LLM proxy service with strategy pattern.

This library provides an extensible LLM proxy with support for
intelligent model routing via RouteLLM and extensible strategy chains.
"""

from nemo_switchyard.config.latency_routing import (
    NemoSwitchyardLatencyRoutingStrategyConfig,
)
from nemo_switchyard.config.model_comparison import (
    NemoSwitchyardModelComparisonStrategyConfig,
)
from nemo_switchyard.config.openai_client import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.config.routellm import (
    ModelBackendConfig,
    NemoSwitchyardRouteLLMStrategyConfig,
    ReasoningEffortPolicy,
)
from nemo_switchyard.config.stats import (
    NemoSwitchyardStatsStrategyConfig,
)
from nemo_switchyard.config.streaming_data_logging import (
    LogFormatterType,
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.config.translator import (
    NemoSwitchyardTranslatorStrategyConfig,
)
from nemo_switchyard.core.exceptions import (
    NemoSwitchyardConfigError,
    NemoSwitchyardError,
    NemoSwitchyardStrategyError,
    NemoSwitchyardStrategyNotFoundError,
)
from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.core.recipes import NemoSwitchyardRecipes, RecipeName
from nemo_switchyard.deprecated.agents_sdk import (
    ModelDescriptor,
    NemoSwitchyardAgentsSdkOrchestratorStrategy,
    NemoSwitchyardAgentsSdkOrchestratorStrategyConfig,
    OrchestratorRecipeFactory,
    OrchestratorRoles,
    SpecialistAgentSpec,
)
from nemo_switchyard.foundation.chat_request import (
    AnthropicChatRequest,
    ChatRequest,
    ChatRequestType,
    OpenAIChatRequest,
    ResponsesChatRequest,
)
from nemo_switchyard.foundation.chat_response import (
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
from nemo_switchyard.foundation.infra import (
    DefaultResponseTranslator,
    LLMBackend,
    LLMBackendTuning,
    OpenAILLMBackend,
    ReasoningEffort,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
    SwitchyardV2,
    SwitchyardV2AnthropicMessagesEndpoint,
    SwitchyardV2OpenAIChatEndpoint,
    SwitchyardV2Recipes,
    SwitchyardV2ResponsesEndpoint,
    build_switchyard_v2_app,
)
from nemo_switchyard.foundation.translation import (
    ChatRequestTranslationEngine,
    ChatResponseTranslationEngine,
)
from nemo_switchyard.foundation.usage_cases.latency_service import (
    EndpointHealthStatus,
    HealthPoller,
    LatencyServiceBackendConfig,
    LatencyServiceEndpoint,
    LatencyServiceLLMBackend,
)
from nemo_switchyard.foundation.usage_cases.random_routing import (
    BackendFormat,
    ModelTokenStats,
    RandomRoutingConfig,
    RandomRoutingLLMBackend,
    RandomRoutingPresets,
    RandomRoutingTier,
    RoutingStats,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator import (
    LangGraphCheckpointerConfig,
    LangGraphNodeConfig,
    LangGraphOrchestratorBackendConfig,
    LangGraphOrchestratorLLMBackend,
    LangGraphOrchestratorStats,
    LangGraphRecipeFactory,
    MCPServerSpec,
)
from nemo_switchyard.log_format import (
    LogFormatter,
    LogFormatterInput,
    MessageHistoryFormatter,
    PairFormatter,
)
from nemo_switchyard.strategy import (
    NemoSwitchyardAnthropicToOpenAIStrategy,
    NemoSwitchyardLatencyRoutingStrategy,
    NemoSwitchyardModelComparisonStrategy,
    NemoSwitchyardNoOpStrategy,
    NemoSwitchyardOpenAIToAnthropicStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardRouteLLMStrategy,
    NemoSwitchyardStatsStrategy,
    NemoSwitchyardStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
)

__all__ = [
    # ChatRequest types (V2)
    "ChatRequest",
    "ChatRequestType",
    "OpenAIChatRequest",
    "ResponsesChatRequest",
    "AnthropicChatRequest",
    # Chain infrastructure (V2)
    "SwitchyardV2",
    "SwitchyardV2Recipes",
    "RequestProcessor",
    "LLMBackend",
    "LLMBackendTuning",
    "ReasoningEffort",
    "ResponseProcessor",
    "ResponseTranslator",
    "OpenAILLMBackend",
    "DefaultResponseTranslator",
    "SwitchyardV2OpenAIChatEndpoint",
    "SwitchyardV2AnthropicMessagesEndpoint",
    "SwitchyardV2ResponsesEndpoint",
    "build_switchyard_v2_app",
    # Latency Service usage case (V2)
    "EndpointHealthStatus",
    "HealthPoller",
    "LatencyServiceBackendConfig",
    "LatencyServiceEndpoint",
    "LatencyServiceLLMBackend",
    # Random Routing usage case (V2)
    "BackendFormat",
    "ModelTokenStats",
    "RandomRoutingConfig",
    "RandomRoutingLLMBackend",
    "RandomRoutingPresets",
    "RandomRoutingTier",
    "RoutingStats",
    # Translation engines (V2)
    "ChatRequestTranslationEngine",
    "ChatResponseTranslationEngine",
    # ChatResponse types (V2)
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
    # Main classes
    "NemoSwitchyard",
    "NemoSwitchyardRecipes",
    "RecipeName",
    # Strategy classes
    "NemoSwitchyardStrategy",
    "NemoSwitchyardRouteLLMStrategy",
    "NemoSwitchyardStatsStrategy",
    "NemoSwitchyardAnthropicToOpenAIStrategy",
    "NemoSwitchyardOpenAIToAnthropicStrategy",
    "NemoSwitchyardStreamingDataLoggingStrategy",
    "NemoSwitchyardNoOpStrategy",
    "NemoSwitchyardModelComparisonStrategy",
    "NemoSwitchyardAgentsSdkOrchestratorStrategy",
    "LangGraphOrchestratorLLMBackend",
    "LangGraphOrchestratorStats",
    "LangGraphRecipeFactory",
    "NemoSwitchyardRequestBufferStrategy",
    "NemoSwitchyardLatencyRoutingStrategy",
    # Log format classes
    "LogFormatter",
    "LogFormatterInput",
    "MessageHistoryFormatter",
    "PairFormatter",
    # Strategy configs
    "ModelBackendConfig",
    "ReasoningEffortPolicy",
    "NemoSwitchyardRouteLLMStrategyConfig",
    "NemoSwitchyardStatsStrategyConfig",
    "NemoSwitchyardTranslatorStrategyConfig",
    "NemoSwitchyardStreamingDataLoggingStrategyConfig",
    "LogFormatterType",
    "NemoSwitchyardModelComparisonStrategyConfig",
    "NemoSwitchyardOpenAIClientStrategyConfig",
    "NemoSwitchyardLatencyRoutingStrategyConfig",
    "NemoSwitchyardAgentsSdkOrchestratorStrategyConfig",
    "LangGraphOrchestratorBackendConfig",
    "LangGraphCheckpointerConfig",
    "LangGraphNodeConfig",
    "MCPServerSpec",
    "ModelDescriptor",
    "OrchestratorRecipeFactory",
    "OrchestratorRoles",
    "SpecialistAgentSpec",
    # Exceptions
    "NemoSwitchyardError",
    "NemoSwitchyardConfigError",
    "NemoSwitchyardStrategyError",
    "NemoSwitchyardStrategyNotFoundError",
]

__version__ = "0.2.0.dev0"
