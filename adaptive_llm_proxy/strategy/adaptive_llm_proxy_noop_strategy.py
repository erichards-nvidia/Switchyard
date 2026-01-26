"""NoOp (do nothing) strategy for demo and testing purposes."""

from typing import TYPE_CHECKING, Any

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy

if TYPE_CHECKING:
    from adaptive_llm_proxy.proxy_context import ProxyContext


class AdaptiveLLMProxyNoOpStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that does nothing - passes through data unchanged.
    
    This strategy is useful for demo and testing purposes.
    """

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """Pass through data unchanged."""
        return data

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Pass through data unchanged."""
        return data
