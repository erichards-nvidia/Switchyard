"""Core subpackage — orchestrator, context, plugins, exceptions, recipes, and LLM clients."""

from nemo_switchyard.core.exceptions import (
    NemoSwitchyardConfigError,
    NemoSwitchyardError,
    NemoSwitchyardStrategyError,
    NemoSwitchyardStrategyNotFoundError,
)
from nemo_switchyard.core.llm_client import (
    AnthropicHTTPClient,
    DictAsObj,
    LiteLLMClient,
    OpenAILLMClient,
    mask_api_key,
)
from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.core.proxy_context import (
    CTX_ORIGINAL_FORMAT,
    CTX_ORIGINAL_MODEL,
    CTX_ORIGINAL_REQUEST,
    CTX_PROXY_ACTUAL_MODEL,
    CTX_ROUTING,
    CTX_ROUTING_DECISION,
    ProxyContext,
)
from nemo_switchyard.core.recipes import NemoSwitchyardRecipes
from nemo_switchyard.core.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision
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

__all__ = [
    "AnyResponseStream",
    "AnthropicChatRequest",
    "AnthropicChatResponse",
    "AnthropicHTTPClient",
    "AnthropicResponseStream",
    "AnthropicStreamingChatResponse",
    "ChatRequest",
    "ChatRequestType",
    "ChatResponse",
    "ChatResponseType",
    "CompletionChatResponse",
    "DictAsObj",
    "LiteLLMClient",
    "NemoSwitchyard",
    "NemoSwitchyardConfigError",
    "NemoSwitchyardError",
    "NemoSwitchyardRecipes",
    "NemoSwitchyardRouterPlugin",
    "NemoSwitchyardStrategyError",
    "NemoSwitchyardStrategyNotFoundError",
    "OpenAIChatRequest",
    "OpenAILLMClient",
    "CTX_ORIGINAL_FORMAT",
    "CTX_ORIGINAL_MODEL",
    "CTX_ORIGINAL_REQUEST",
    "CTX_PROXY_ACTUAL_MODEL",
    "CTX_ROUTING",
    "CTX_ROUTING_DECISION",
    "ProxyContext",
    "ResponseStream",
    "ResponsesApiChatResponse",
    "ResponsesApiStream",
    "ResponsesApiStreamingChatResponse",
    "ResponsesChatRequest",
    "RoutingDecision",
    "StreamingChatResponse",
    "mask_api_key",
]
