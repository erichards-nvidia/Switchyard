"""ProxyContext for sharing data between strategies in the chain."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProxyContext:
    """
    Shared context passed through the strategy chain.

    This is a generic metadata container that strategies can use to share data.
    The proxy creates it at the start of each request and passes it to all strategies.

    Common keys used by built-in strategies:
        - "original_request": Stored by RequestBufferStrategy, used by StreamingDataLoggingStrategy
        - "response": Stored by proxy after LLM strategy returns non-dict result

    Example:
        ctx.metadata["original_request"] = kwargs.copy()
        ctx.metadata["my_custom_data"] = {"key": "value"}
    """

    metadata: dict[str, Any] = field(default_factory=dict)
