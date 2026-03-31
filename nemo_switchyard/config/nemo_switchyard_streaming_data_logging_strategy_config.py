"""Configuration for the Streaming Data Logging strategy."""

from dataclasses import dataclass
from enum import Enum


class LogEntryProcessorType(str, Enum):
    """Enum for log entry processor types."""

    MESSAGE_HISTORY = "message_history"  # Current format (default)
    PAIR = "pair"  # OpenCode trace format


@dataclass
class NemoSwitchyardStreamingDataLoggingStrategyConfig:
    """
    Configuration for NemoSwitchyardStreamingDataLoggingStrategy.

    This config controls how streaming response data is logged.
    The strategy wraps AsyncStream responses to accumulate content
    while forwarding chunks, then logs the complete conversation.

    Each request/response pair is immediately written to its own JSON file.
    This ensures no data loss and simplifies trace collection.

    Attributes:
        log_dir: Directory to store JSON log files (one per request/response pair).
        include_tool_calls: Whether to log tool/function calls from streaming responses.
        include_system_prompt: Whether to include system prompts in logs.
        max_content_length: Max content length before truncation (None = unlimited).
        processor_type: Type of processor to use ("message_history" or "pair").
        provider_id: Provider ID for pair processor.
        agent: Agent name for pair processor.
        include_system_info: Whether to include system info in pair processor logs.
    
    Note:
        Session ID for PairProcessor is extracted dynamically from each request
        via the `proxy_x_session_id` header. If not provided, a new UUID is
        generated per request.
    """

    log_dir: str = "./logs/streaming_data"
    include_tool_calls: bool = True
    include_system_prompt: bool = True
    max_content_length: int | None = None

    # Processor selection
    processor_type: str = "message_history"

    # Pair processor options
    provider_id: str = "openai"
    agent: str = "assistant"
    include_system_info: bool = True

    def get_processor_type_enum(self) -> LogEntryProcessorType:
        """
        Get the processor type as an enum.

        Returns:
            The LogEntryProcessorType enum value.

        Raises:
            ValueError: If the processor_type is not a valid enum value.
        """
        return LogEntryProcessorType(self.processor_type.lower())
