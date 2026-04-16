"""
NemoSwitchyard - A chainable LLM proxy service with strategy pattern.

This library provides an extensible LLM proxy with support for
intelligent model routing via RouteLLM and extensible strategy chains.
"""

from nemo_switchyard.chat_request import (
    AnthropicChatRequest,
    ChatRequest,
    ChatRequestType,
    OpenAIChatRequest,
    ResponsesChatRequest,
)
from nemo_switchyard.chat_response import (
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
from nemo_switchyard.translation import (
    ChatRequestTranslationEngine,
    ChatResponseTranslationEngine,
)
from nemo_switchyard.config.latency_routing import (
    NemoSwitchyardLatencyRoutingStrategyConfig,
)
from nemo_switchyard.config.model_comparison import (
    NemoSwitchyardModelComparisonStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_latency_service_routing_strategy_config import (
    NemoSwitchyardLatencyServiceRoutingStrategyConfig,
)
from nemo_switchyard.config.openai_client import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.config.orchestrator.agents_sdk import (
    ModelDescriptor,
    NemoSwitchyardAgentsSdkOrchestratorStrategyConfig,
    SpecialistAgentSpec,
)
from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphCheckpointerConfig,
    LangGraphNodeConfig,
    MCPServerSpec,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)
from nemo_switchyard.config.orchestrator.recipes import (
    OrchestratorRecipeFactory,
    OrchestratorRoles,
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
from nemo_switchyard.infra import (
    LLMBackend,
    OpenAILLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
    SwitchyardV2,
)
from nemo_switchyard.log_format import (
    LogFormatter,
    LogFormatterInput,
    MessageHistoryFormatter,
    PairFormatter,
)
from nemo_switchyard.strategy import (
    NemoSwitchyardAgentsSdkOrchestratorStrategy,
    NemoSwitchyardAnthropicToOpenAIStrategy,
    NemoSwitchyardLangGraphOrchestratorStrategy,
    NemoSwitchyardLatencyRoutingStrategy,
    NemoSwitchyardLatencyServiceRoutingStrategy,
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
    "RequestProcessor",
    "LLMBackend",
    "ResponseProcessor",
    "ResponseTranslator",
    "OpenAILLMBackend",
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
    "NemoSwitchyardLangGraphOrchestratorStrategy",
    "NemoSwitchyardRequestBufferStrategy",
    "NemoSwitchyardLatencyRoutingStrategy",
    "NemoSwitchyardLatencyServiceRoutingStrategy",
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
    "NemoSwitchyardLatencyServiceRoutingStrategyConfig",
    "NemoSwitchyardAgentsSdkOrchestratorStrategyConfig",
    "NemoSwitchyardLangGraphOrchestratorStrategyConfig",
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

__version__ = "0.1.0"
