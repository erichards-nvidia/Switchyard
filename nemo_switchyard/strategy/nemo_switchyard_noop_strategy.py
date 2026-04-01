"""NoOp (do nothing) strategy for demo and testing purposes."""

from typing import TYPE_CHECKING, Any

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext


class NemoSwitchyardNoOpStrategy(NemoSwitchyardStrategy):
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
