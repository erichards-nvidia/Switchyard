"""Abstract base class for AdaptiveLLMProxy strategies."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from adaptive_llm_proxy.proxy_context import ProxyContext


class AdaptiveLLMProxyStrategy(ABC):
    """
    Abstract base class for all proxy strategies.
    
    Strategies are chained together in a linear pipeline. Each strategy
    receives a ProxyContext and data, processes it, and returns the result
    to pass to the next strategy.
    
    The data can be anything - request kwargs dict, response object, etc.
    Strategies handle whatever they receive and return whatever makes sense.
    
    The ProxyContext provides shared state across the chain via ctx.metadata.
    
    All strategies must implement both sync and async versions.
    """
    
    @abstractmethod
    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Sync: Process the data.
        
        Args:
            ctx: The shared proxy context for this request.
            data: The data from the previous strategy (kwargs dict or response).
            
        Returns:
            Any: Result to pass to the next strategy.
        """
        pass
    
    @abstractmethod
    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Async: Process the data.
        
        Args:
            ctx: The shared proxy context for this request.
            data: The data from the previous strategy (kwargs dict or response).
            
        Returns:
            Any: Result to pass to the next strategy.
        """
        pass
