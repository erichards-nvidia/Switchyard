"""Abstract base class for log entry processors."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext


@dataclass
class LogFormatterInput:
    """Input data for log entry processors."""

    ctx: "ProxyContext"
    accumulated_content: str
    tool_calls: list[dict[str, Any]]
    usage: dict[str, int]
    original_request: dict[str, Any]
    reasoning_content: str | None = None


class LogFormatter(ABC):
    """Abstract base class for log entry processors."""

    @abstractmethod
    def process(self, input_data: LogFormatterInput) -> dict[str, Any]:
        """
        Process input and return log entry dict.

        Args:
            input_data: The processor input containing context, content, tool calls,
                       usage statistics, and the original request.

        Returns:
            A dictionary representing the log entry in the processor's format.
        """
        pass
