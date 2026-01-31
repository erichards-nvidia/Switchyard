"""Configuration for the Streaming Data Logging strategy."""

from dataclasses import dataclass


@dataclass
class AdaptiveLLMProxyStreamingDataLoggingStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyStreamingDataLoggingStrategy.

    This config controls how streaming response data is logged.
    The strategy wraps AsyncStream responses to accumulate content
    while forwarding chunks, then logs the complete conversation.

    Attributes:
        log_dir: Directory to store JSONL log files.
        buffer_size: Number of entries to buffer before flushing to disk.
        flush_interval: Seconds between periodic flushes.
        daily_rotation: Whether to rotate log files daily.
        include_tool_calls: Whether to log tool/function calls from streaming responses.
        include_system_prompt: Whether to include system prompts in logs.
        max_content_length: Max content length before truncation (None = unlimited).
    """

    log_dir: str = "./logs/streaming_data"
    buffer_size: int = 50
    flush_interval: float = 10.0
    daily_rotation: bool = True
    include_tool_calls: bool = True
    include_system_prompt: bool = True
    max_content_length: int | None = None
    # Session-based logging: flush when response has no tool_calls (session end heuristic)
    session_based_logging: bool = False
