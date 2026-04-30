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

# NOTE on agents-SDK symbols:
# ``nemo_switchyard.deprecated.agents_sdk.strategy`` imports the external
# ``agents`` package at module load time. Eagerly re-exporting its
# symbols from this file would force every ``import nemo_switchyard``
# user to install ``openai-agents`` even if they never touch the
# deprecated orchestrator. The re-exports are preserved for backward
# compatibility via PEP 562 ``__getattr__`` below — they load lazily
# on first access, and raise a clear install-hint when the ``[agents]``
# extra is absent.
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
    MiddlewareBundle,
    MiddlewareFactory,
    OpenAILLMBackend,
    ReasoningEffort,
    RequestPipeline,
    RequestProcessor,
    ResourceCache,
    ResponsePipeline,
    ResponseProcessor,
    ResponseTranslator,
    SwitchyardV2,
    SwitchyardV2AnthropicMessagesEndpoint,
    SwitchyardV2OpenAIChatEndpoint,
    SwitchyardV2Recipes,
    SwitchyardV2ResponsesEndpoint,
    build_switchyard_v2_app,
    discover,
    lookup,
    register,
    registered_names,
    unregister,
)
from nemo_switchyard.foundation.infra.backends.routellm_llm_backend import (
    CTX_ROUTELLM_TIER,
    RouteLLMLLMBackend,
)
from nemo_switchyard.foundation.infra.factories import (
    IntakeSinkFactory,
    PassthroughConfig,
    PassthroughFactory,
)
from nemo_switchyard.foundation.infra.factories.routellm import (
    RouteLLMConfig,
    RouteLLMFactory,
)
from nemo_switchyard.foundation.infra.processors.routellm_request_processor import (
    RouteLLMRequestProcessor,
)
from nemo_switchyard.foundation.translation import (
    ChatRequestTranslationEngine,
    ChatResponseTranslationEngine,
)
from nemo_switchyard.foundation.usage_cases.intake_sink import (
    IntakePayloadBuilder,
    IntakeRequestProcessor,
    IntakeResponseProcessor,
    IntakeSinkConfig,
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
    BackendTier,
    ModelTokenStats,
    RandomRoutingConfig,
    RandomRoutingLLMBackend,
    RandomRoutingPresets,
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
    # Middleware factory registry (V2)
    "MiddlewareBundle",
    "MiddlewareFactory",
    "PassthroughConfig",
    "PassthroughFactory",
    "discover",
    "lookup",
    "register",
    "registered_names",
    "unregister",
    # Latency Service usage case (V2)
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
    # Random Routing usage case (V2)
    "BackendFormat",
    "RandomRoutingConfig",
    "RandomRoutingLLMBackend",
    "RandomRoutingPresets",
    "BackendTier",
    "RoutingStats",
    "ModelTokenStats",
    # RouteLLM (V2)
    "CTX_ROUTELLM_TIER",
    "RouteLLMConfig",
    "RouteLLMFactory",
    "RouteLLMLLMBackend",
    "RouteLLMRequestProcessor",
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

__version__ = "0.2.0.dev1"


# ---------------------------------------------------------------------------
# PEP 562 lazy re-exports for optional-extras-gated symbols.
#
# Motivation: the default install (``pip install nemo-switchyard``) must
# not require the ``openai-agents`` SDK. The ``deprecated.agents_sdk``
# module imports the external ``agents`` package at load time, so
# eagerly importing from it would crash ``import nemo_switchyard`` on a
# slim install. Lazy-loading these symbols preserves the historical
# top-level API while gating the dependency behind the ``[agents]``
# extra.
# ---------------------------------------------------------------------------

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # agents-SDK deprecated orchestrator → pip install nemo-switchyard[agents]
    "ModelDescriptor": ("nemo_switchyard.deprecated.agents_sdk", "agents"),
    "NemoSwitchyardAgentsSdkOrchestratorStrategy": (
        "nemo_switchyard.deprecated.agents_sdk", "agents",
    ),
    "NemoSwitchyardAgentsSdkOrchestratorStrategyConfig": (
        "nemo_switchyard.deprecated.agents_sdk", "agents",
    ),
    "OrchestratorRecipeFactory": ("nemo_switchyard.deprecated.agents_sdk", "agents"),
    "OrchestratorRoles": ("nemo_switchyard.deprecated.agents_sdk", "agents"),
    "SpecialistAgentSpec": ("nemo_switchyard.deprecated.agents_sdk", "agents"),
}


def __getattr__(name: str):  # type: ignore[no-untyped-def]
    """Lazily resolve optional-extras-gated re-exports.

    First-access fetches the symbol from its source module. Caches the
    result on the module so subsequent lookups bypass this hook. On
    ``ImportError``, rewrites the exception with a concrete install
    hint for the matching extra.
    """
    if name in _LAZY_EXPORTS:
        import importlib

        source_module, extra = _LAZY_EXPORTS[name]
        try:
            module = importlib.import_module(source_module)
        except ImportError as e:
            raise ImportError(
                f"{name} requires the optional '[{extra}]' dependency group. "
                f"Install with: pip install 'nemo-switchyard[{extra}]'",
            ) from e
        value = getattr(module, name)
        # Cache for future attribute accesses.
        globals()[name] = value
        return value
    raise AttributeError(f"module 'nemo_switchyard' has no attribute {name!r}")
