"""V2 chain infrastructure — executor, role ABCs, built-in implementations, and HTTP serving."""

from nemo_switchyard.foundation.infra.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)
from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.infra.backends.openai_llm_backend import OpenAILLMBackend
from nemo_switchyard.foundation.infra.endpoints.anthropic_messages_endpoint import (
    SwitchyardV2AnthropicMessagesEndpoint,
)
from nemo_switchyard.foundation.infra.endpoints.openai_chat_endpoint import (
    SwitchyardV2OpenAIChatEndpoint,
)
from nemo_switchyard.foundation.infra.endpoints.responses_endpoint import (
    SwitchyardV2ResponsesEndpoint,
)

# Importing the ``factories`` package triggers ``register(...)`` side-effects
# for every built-in factory so ``lookup("passthrough")`` etc. work without
# the caller having to know about the discover-by-entry-point path.
from nemo_switchyard.foundation.infra.factories import (
    IntakeSinkFactory,
    PassthroughConfig,
    PassthroughFactory,
)
from nemo_switchyard.foundation.infra.middleware_bundle import MiddlewareBundle
from nemo_switchyard.foundation.infra.recipes import SwitchyardV2Recipes
from nemo_switchyard.foundation.infra.registry import (
    BaseMiddlewareFactory,
    MiddlewareFactory,
    discover,
    lookup,
    register,
    registered_names,
    unregister,
)
from nemo_switchyard.foundation.infra.request_pipeline import RequestPipeline
from nemo_switchyard.foundation.infra.resource_cache import ResourceCache
from nemo_switchyard.foundation.infra.response_pipeline import ResponsePipeline
from nemo_switchyard.foundation.infra.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
)
from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2
from nemo_switchyard.foundation.infra.translators.default_response_translator import (
    DefaultResponseTranslator,
)
from nemo_switchyard.foundation.server.switchyard_v2_app import build_switchyard_v2_app

__all__ = [
    "BackendFormat",
    "BackendTier",
    "BaseMiddlewareFactory",
    "DefaultResponseTranslator",
    "IntakeSinkFactory",
    "LLMBackend",
    "LLMBackendTuning",
    "MiddlewareBundle",
    "MiddlewareFactory",
    "OpenAILLMBackend",
    "PassthroughConfig",
    "PassthroughFactory",
    "ReasoningEffort",
    "RequestPipeline",
    "RequestProcessor",
    "ResourceCache",
    "ResponsePipeline",
    "ResponseProcessor",
    "ResponseTranslator",
    "SwitchyardV2",
    "SwitchyardV2AnthropicMessagesEndpoint",
    "SwitchyardV2OpenAIChatEndpoint",
    "SwitchyardV2Recipes",
    "SwitchyardV2ResponsesEndpoint",
    "build_switchyard_v2_app",
    "discover",
    "lookup",
    "register",
    "registered_names",
    "unregister",
]
