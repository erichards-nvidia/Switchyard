"""Request buffer strategy for storing original request in context."""

from copy import deepcopy
from typing import TYPE_CHECKING, Any

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext


class NemoSwitchyardRequestBufferStrategy(NemoSwitchyardStrategy):
    """
    Strategy that buffers the original request into context metadata.

    This strategy should be placed FIRST in the chain when you need to
    preserve the original request for later strategies (e.g., StreamingDataLoggingStrategy).

    It stores the incoming data in ctx.metadata["original_request"] and
    passes data through unchanged.
    """

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """Store original request in context and pass through."""
        ctx.metadata["original_request"] = deepcopy(data)
        return data

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Store original request in context and pass through."""
        ctx.metadata["original_request"] = deepcopy(data)
        return data
