"""Abstract base class for composable NemoSwitchyard endpoint modules.

Endpoint modules are composable "lego blocks" for the API surface,
mirroring how strategies are composable blocks for the processing pipeline.

The word "router" is reserved for the future LLM routing feature.
FastAPI APIRouter instances are an internal implementation detail,
never exposed in public API or naming.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI


class NemoSwitchyardEndpoint(ABC):
    """
    Abstract base class for composable endpoint modules.

    Each endpoint module encapsulates a set of HTTP routes (e.g., OpenAI chat,
    Anthropic messages, health checks) and registers them onto a FastAPI app.

    Endpoint modules are composed into a list, just like strategies:

    ```python
    endpoints = [
        HealthEndpoint(),
        OpenAIChatEndpoint(),
        AnthropicMessagesEndpoint(),
    ]
    server_config = NemoSwitchyardServerConfig(endpoints=endpoints)
    ```
    """

    @abstractmethod
    def register(self, app: "FastAPI") -> None:
        """
        Register this endpoint's routes onto the FastAPI application.

        Args:
            app: The FastAPI application instance to register routes on.
        """
        pass

    @property
    def name(self) -> str:
        """Human-readable name for logging and introspection."""
        return type(self).__name__
