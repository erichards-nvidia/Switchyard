"""Configuration for the Streaming Data Logging strategy."""

from dataclasses import dataclass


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
    """

    log_dir: str = "./logs/streaming_data"
    include_tool_calls: bool = True
    include_system_prompt: bool = True
    max_content_length: int | None = None
