"""Abstract base class for AdaptiveLLMProxy strategies."""

from abc import ABC, abstractmethod
from typing import Any


class AdaptiveLLMProxyStrategy(ABC):
    """
    Abstract base class for all proxy strategies.
    
    Strategies are chained together in a linear pipeline. Each strategy
    receives kwargs, processes them, and returns either:
    - A dict of modified kwargs to pass to the next strategy
    - A final response (only valid for the last strategy in the chain)
    
    All strategies must implement both sync and async versions.
    """
    
    @abstractmethod
    def process(self, **kwargs: Any) -> dict[str, Any] | Any:
        """
        Sync: Process the request.
        
        Args:
            **kwargs: The request parameters (OpenAI format).
            
        Returns:
            dict: Modified kwargs to pass to the next strategy.
            Any: Final response (only valid for last strategy in chain).
        """
        pass
    
    @abstractmethod
    async def aprocess(self, **kwargs: Any) -> dict[str, Any] | Any:
        """
        Async: Process the request.
        
        Args:
            **kwargs: The request parameters (OpenAI format).
            
        Returns:
            dict: Modified kwargs to pass to the next strategy.
            Any: Final response (only valid for last strategy in chain).
        """
        pass
