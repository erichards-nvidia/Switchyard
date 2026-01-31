"""Configuration for the Streaming Data Logging strategy."""

from dataclasses import dataclass


@dataclass
class AdaptiveLLMProxyStreamingDataLoggingStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyStreamingDataLoggingStrategy.

    This config controls how streaming response data is logged.
    The strategy wraps AsyncStream responses to accumulate content
    while forwarding chunks, then logs the complete conversation.

    Session-based logging is always enabled: each session (sequence of
    tool calls ending with a non-tool-call response) is written to a
    dedicated JSON file.

    Attributes:
        log_dir: Directory to store JSON log files (one per session).
        include_tool_calls: Whether to log tool/function calls from streaming responses.
        include_system_prompt: Whether to include system prompts in logs.
        max_content_length: Max content length before truncation (None = unlimited).
        sync_mode: If True (default), flush each entry immediately to disk for reliability.
            If False, buffer entries until session ends (better performance, use --async-mode).
    """

    log_dir: str = "./logs/streaming_data"
    include_tool_calls: bool = True
    include_system_prompt: bool = True
    max_content_length: int | None = None
    sync_mode: bool = True
