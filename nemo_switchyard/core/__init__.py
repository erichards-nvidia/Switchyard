"""Core subpackage — orchestrator, context, plugins, exceptions, recipes, and LLM clients."""

from nemo_switchyard.core.llm_client import (
    AnthropicHTTPClient,
    DictAsObj,
    LiteLLMClient,
    OpenAILLMClient,
    mask_api_key,
)
from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.core.nemo_switchyard_exceptions import (
    NemoSwitchyardConfigError,
    NemoSwitchyardError,
    NemoSwitchyardStrategyError,
    NemoSwitchyardStrategyNotFoundError,
)
from nemo_switchyard.core.nemo_switchyard_recipes import NemoSwitchyardRecipes
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.core.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision

__all__ = [
    "AnthropicHTTPClient",
    "DictAsObj",
    "LiteLLMClient",
    "NemoSwitchyard",
    "NemoSwitchyardConfigError",
    "NemoSwitchyardError",
    "NemoSwitchyardRecipes",
    "NemoSwitchyardRouterPlugin",
    "NemoSwitchyardStrategyError",
    "NemoSwitchyardStrategyNotFoundError",
    "OpenAILLMClient",
    "ProxyContext",
    "RoutingDecision",
    "mask_api_key",
]
