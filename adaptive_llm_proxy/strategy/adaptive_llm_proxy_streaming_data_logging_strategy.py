"""Streaming Data Logging strategy for capturing streaming responses."""

import json
import logging
import threading
import uuid as uuid_lib
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Optional

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_streaming_data_logging_strategy_config import (
    AdaptiveLLMProxyStreamingDataLoggingStrategyConfig,
)

if TYPE_CHECKING:
    from adaptive_llm_proxy.proxy_context import ProxyContext


logger = logging.getLogger(__name__)


class StreamingResponseWrapper:
    """
    Wraps an AsyncStream to accumulate content while yielding chunks.

    This wrapper is transparent to the consumer - it yields the same chunks
    as the original stream. But it also accumulates the content internally
    and calls a logging callback when the stream is exhausted.
    """

    def __init__(
        self,
        stream: AsyncIterator[Any],
        ctx: "ProxyContext",
        log_callback: Callable[["ProxyContext", str, list[dict[str, Any]], dict[str, int]], None],
        max_content_length: int | None = None,
    ) -> None:
        """
        Initialize the streaming response wrapper.

        Args:
            stream: The original AsyncStream from the LLM client.
            ctx: The proxy context with request metadata.
            log_callback: Function to call with accumulated content when stream ends.
            max_content_length: Max content length before truncation.
        """
        self._stream = stream
        self._ctx = ctx
        self._log_callback = log_callback
        self._max_content_length = max_content_length

        # Accumulated data
        self._accumulated_content = ""
        self._tool_calls: list[dict[str, Any]] = []
        self._finish_reason: str | None = None
        self._usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        # Track if we've already logged (to avoid double logging)
        self._logged = False

    def _accumulate_chunk(self, chunk: Any) -> None:
        """Extract and accumulate content from a streaming chunk."""
        try:
            # Capture usage from the final chunk (when stream_options.include_usage=True)
            # Usage appears at the top level of the chunk, not in choices
            usage = getattr(chunk, "usage", None)
            if usage:
                self._usage["prompt_tokens"] = getattr(usage, "prompt_tokens", 0) or 0
                self._usage["completion_tokens"] = getattr(usage, "completion_tokens", 0) or 0
                self._usage["total_tokens"] = getattr(usage, "total_tokens", 0) or 0

            if not hasattr(chunk, "choices") or not chunk.choices:
                return

            choice = chunk.choices[0]
            delta = getattr(choice, "delta", None)

            if delta:
                # Accumulate text content
                content = getattr(delta, "content", None)
                if content:
                    self._accumulated_content += content

                # Accumulate tool calls
                tool_calls = getattr(delta, "tool_calls", None)
                if tool_calls:
                    for tc in tool_calls:
                        tc_dict = {
                            "id": getattr(tc, "id", None),
                            "type": getattr(tc, "type", "function"),
                            "function": {},
                        }
                        func = getattr(tc, "function", None)
                        if func:
                            tc_dict["function"] = {
                                "name": getattr(func, "name", None),
                                "arguments": getattr(func, "arguments", ""),
                            }
                        # Merge with existing tool call if same index
                        index = getattr(tc, "index", len(self._tool_calls))
                        if index < len(self._tool_calls):
                            # Append to existing arguments
                            existing = self._tool_calls[index]
                            if tc_dict["function"].get("arguments"):
                                existing["function"]["arguments"] = (
                                    existing["function"].get("arguments", "")
                                    + tc_dict["function"]["arguments"]
                                )
                            if tc_dict["id"]:
                                existing["id"] = tc_dict["id"]
                            if tc_dict["function"].get("name"):
                                existing["function"]["name"] = tc_dict["function"]["name"]
                        else:
                            self._tool_calls.append(tc_dict)

            # Capture finish reason
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason:
                self._finish_reason = finish_reason

        except Exception as e:
            logger.warning(f"Error accumulating streaming chunk: {e}")

    def _do_log(self) -> None:
        """Log the accumulated content (called once when stream ends)."""
        if self._logged:
            return
        self._logged = True

        # Truncate if needed
        content = self._accumulated_content
        if self._max_content_length and len(content) > self._max_content_length:
            content = content[: self._max_content_length] + "...[truncated]"

        try:
            self._log_callback(self._ctx, content, self._tool_calls, self._usage)
        except Exception as e:
            logger.error(f"Error in streaming log callback: {e}")

    def __aiter__(self) -> "StreamingResponseWrapper":
        """Return self as the async iterator."""
        return self

    async def __anext__(self) -> Any:
        """Get the next chunk from the stream."""
        try:
            chunk = await self._stream.__anext__()
            self._accumulate_chunk(chunk)
            return chunk
        except StopAsyncIteration:
            # Stream exhausted - log the accumulated content
            self._do_log()
            raise


class AdaptiveLLMProxyStreamingDataLoggingStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that logs streaming response data for RL training pipelines.

    This strategy wraps AsyncStream responses to:
    1. Pass through chunks unchanged (transparent to the endpoint)
    2. Accumulate content as chunks flow through
    3. Log the complete conversation when the stream ends

    For non-streaming responses, it passes through unchanged (use
    AdaptiveLLMProxyRLDataLoggingStrategy for non-streaming logging).

    Example:

    ```python
    config = AdaptiveLLMProxyStreamingDataLoggingStrategyConfig(
        log_dir="./streaming_logs",
    )
    strategies = [
        AdaptiveLLMProxyOpenAIClientStrategy(openai_config),
        AdaptiveLLMProxyStreamingDataLoggingStrategy(config),
    ]
    ```
    """

    def __init__(
        self,
        config: Optional[AdaptiveLLMProxyStreamingDataLoggingStrategyConfig] = None,
    ) -> None:
        """
        Initialize the Streaming Data Logging strategy.

        Args:
            config: Strategy configuration. If None, uses default values.
        """
        if config is None:
            config = AdaptiveLLMProxyStreamingDataLoggingStrategyConfig()

        self.config = config
        self.log_dir = Path(config.log_dir)

        # Buffer for batching writes
        self._buffer: list[dict[str, Any]] = []
        self._lock = threading.Lock()

        # Session buffer for session-based logging (Option B heuristic)
        # Accumulates all turns until response has no tool_calls
        self._session_buffer: list[dict[str, Any]] = []
        self._session_id: str | None = None

        # Stats
        self._entries_logged = 0
        self._entries_flushed = 0
        self._sessions_flushed = 0

        # Ensure log directory exists
        self.log_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Streaming Data Logging initialized. Output: {self.log_dir}"
        )

    def _get_log_file(self) -> Path:
        """Get the current log file path."""
        if self.config.daily_rotation:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            return self.log_dir / f"streaming_data_{date_str}.jsonl"
        return self.log_dir / "streaming_data.jsonl"

    def _get_session_log_file(self, session_id: str) -> Path:
        """
        Get the log file path for a specific session.

        Naming convention: {timestamp}_ses_{session_id}_trace_{trace_id}_{suffix}.json
        Example: 2026-01-23T19-51-22-407Z_ses_abc123def456_trace_mkraqggc_07ls1a01.json
        """
        # ISO timestamp with dashes instead of colons (file-safe)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%f")[:-3] + "Z"
        # Generate trace and suffix IDs
        trace_id = str(uuid_lib.uuid4())[:8]
        suffix_id = str(uuid_lib.uuid4())[:8]
        return self.log_dir / f"{timestamp}_ses_{session_id}_trace_{trace_id}_{suffix_id}.json"

    def _truncate_content(self, content: str) -> str:
        """Truncate content if it exceeds the configured limit."""
        if self.config.max_content_length and len(content) > self.config.max_content_length:
            return content[: self.config.max_content_length] + "...[truncated]"
        return content

    def _extract_messages_from_request(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract messages from the original request."""
        messages = []
        raw_messages = request.get("messages", [])

        for msg in raw_messages:
            role = msg.get("role", "")

            if role == "system" and not self.config.include_system_prompt:
                continue

            msg_dict: dict[str, Any] = {"role": role}

            content = msg.get("content", "")
            if isinstance(content, str):
                msg_dict["content"] = self._truncate_content(content)
            else:
                msg_dict["content"] = content

            # Preserve tool-related fields
            if "tool_calls" in msg:
                msg_dict["tool_calls"] = msg["tool_calls"]
            if "tool_call_id" in msg:
                msg_dict["tool_call_id"] = msg["tool_call_id"]
            if "name" in msg:
                msg_dict["name"] = msg["name"]

            messages.append(msg_dict)

        return messages

    def _extract_tools_from_request(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract tool definitions from the original request."""
        tools = []
        raw_tools = request.get("tools", [])

        for tool in raw_tools:
            if isinstance(tool, dict):
                tool_entry: dict[str, Any] = {}

                if "function" in tool:
                    func = tool["function"]
                    tool_entry["id"] = func.get("name", "")
                    tool_entry["description"] = func.get("description", "")
                    if "parameters" in func:
                        tool_entry["inputSchema"] = {"jsonSchema": func["parameters"]}
                else:
                    tool_entry["id"] = tool.get("name", tool.get("id", ""))
                    tool_entry["description"] = tool.get("description", "")
                    if "input_schema" in tool:
                        tool_entry["inputSchema"] = {"jsonSchema": tool["input_schema"]}
                    elif "parameters" in tool:
                        tool_entry["inputSchema"] = {"jsonSchema": tool["parameters"]}

                tools.append(tool_entry)

        return tools

    def _log_streaming_response(
        self,
        ctx: "ProxyContext",
        accumulated_content: str,
        tool_calls: list[dict[str, Any]],
        usage: dict[str, int],
    ) -> None:
        """
        Log the streaming response after accumulation.

        This is called by StreamingResponseWrapper when the stream ends.

        Args:
            ctx: The proxy context with request metadata.
            accumulated_content: The accumulated assistant response content.
            tool_calls: List of tool calls made by the assistant.
            usage: Token usage dict with prompt_tokens, completion_tokens, total_tokens.
        """
        # Get original request from context
        request = ctx.metadata.get("original_request") or {}

        # Build messages list
        messages = self._extract_messages_from_request(request)

        # Add assistant response
        assistant_msg: dict[str, Any] = {"role": "assistant"}
        if accumulated_content:
            assistant_msg["content"] = self._truncate_content(accumulated_content)
        if tool_calls and self.config.include_tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        # Extract tools
        tools = self._extract_tools_from_request(request)

        # Get tool choice
        tool_choice = request.get("tool_choice", "auto")
        if isinstance(tool_choice, dict):
            tool_choice = tool_choice.get("type", "auto")

        # Build entry with token usage from streaming response
        entry = {
            "uuid": str(uuid_lib.uuid4()),
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice if isinstance(tool_choice, str) else "auto",
            "token_count": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
            "is_valid": True,
        }

        if self.config.session_based_logging:
            self._write_entry_session_based(entry, has_tool_calls=bool(tool_calls))
        else:
            self._write_entry(entry)

    def _write_entry(self, entry: dict[str, Any]) -> None:
        """Write an entry to the buffer and flush if needed."""
        should_flush = False
        with self._lock:
            self._buffer.append(entry)
            self._entries_logged += 1
            should_flush = len(self._buffer) >= self.config.buffer_size

        if should_flush:
            self._flush()

    def _write_entry_session_based(self, entry: dict[str, Any], has_tool_calls: bool) -> None:
        """
        Write an entry using session-based logging.

        Heuristic: If response has no tool_calls, the session is complete.
        Flush all buffered entries for this session to a dedicated file.

        Args:
            entry: The entry to write.
            has_tool_calls: Whether the response contained tool calls.
        """
        with self._lock:
            # Start new session if needed
            if self._session_id is None:
                # Generate session ID similar to OpenCode format (longer ID)
                self._session_id = str(uuid_lib.uuid4()).replace("-", "")[:24]
                logger.info(f"Starting new session: {self._session_id}")

            self._session_buffer.append(entry)
            self._entries_logged += 1

            if not has_tool_calls:
                # No tool calls = session end, flush the session
                logger.info(
                    f"Session {self._session_id} ended (no tool_calls). "
                    f"Flushing {len(self._session_buffer)} entries."
                )
                self._flush_session()

    def _flush_session(self) -> None:
        """Flush the current session buffer to a dedicated JSON file."""
        # Must be called with lock held
        if not self._session_buffer:
            return

        session_id = self._session_id or str(uuid_lib.uuid4())[:8]
        entries_to_write = self._session_buffer.copy()
        self._session_buffer.clear()
        self._session_id = None  # Reset for next session

        log_file = self._get_session_log_file(session_id)
        try:
            # Write as a JSON array (proper .json format)
            with open(log_file, "w", encoding="utf-8") as f:
                json.dump(entries_to_write, f, ensure_ascii=False, indent=2)
            self._entries_flushed += len(entries_to_write)
            self._sessions_flushed += 1
            logger.info(f"Flushed session {session_id} ({len(entries_to_write)} entries) to {log_file}")
        except Exception as e:
            logger.error(f"Failed to flush session data: {e}")
            # Put entries back in buffer
            self._session_buffer = entries_to_write + self._session_buffer
            self._session_id = session_id

    def _flush(self) -> None:
        """Flush buffered entries to disk."""
        with self._lock:
            if not self._buffer:
                return
            entries_to_write = self._buffer.copy()
            self._buffer.clear()

        log_file = self._get_log_file()
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                for entry in entries_to_write:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    self._entries_flushed += 1
            logger.debug(f"Flushed {len(entries_to_write)} streaming entries to {log_file}")
        except Exception as e:
            logger.error(f"Failed to flush streaming data: {e}")
            # Put entries back in buffer
            with self._lock:
                self._buffer = entries_to_write + self._buffer

    def _is_async_stream(self, data: Any) -> bool:
        """Check if data is an async stream/iterator."""
        # Check for common async stream types
        type_name = type(data).__name__
        if "AsyncStream" in type_name or "AsyncIterator" in type_name:
            return True
        # Check if it has async iterator protocol
        return hasattr(data, "__aiter__") and hasattr(data, "__anext__")

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Process sync responses (pass through unchanged).

        For sync responses, this strategy does nothing - use
        AdaptiveLLMProxyRLDataLoggingStrategy for non-streaming logging.
        """
        return data

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Process async responses, wrapping streams for logging.

        If data is an AsyncStream, wraps it in StreamingResponseWrapper
        to accumulate content while forwarding chunks.
        """
        if self._is_async_stream(data):
            logger.debug("Wrapping async stream for logging")
            return StreamingResponseWrapper(
                stream=data,
                ctx=ctx,
                log_callback=self._log_streaming_response,
                max_content_length=self.config.max_content_length,
            )

        # Non-streaming response - pass through unchanged
        return data

    def flush(self) -> None:
        """Manually flush any buffered entries."""
        self._flush()
        # Also flush any pending session data
        if self.config.session_based_logging:
            with self._lock:
                if self._session_buffer:
                    logger.info(f"Force-flushing incomplete session {self._session_id}")
                    self._flush_session()

    def get_stats(self) -> dict[str, Any]:
        """Get logging statistics."""
        stats = {
            "entries_logged": self._entries_logged,
            "entries_flushed": self._entries_flushed,
            "buffer_size": len(self._buffer),
            "log_dir": str(self.log_dir),
            "log_file": str(self._get_log_file()),
        }
        if self.config.session_based_logging:
            stats["session_based_logging"] = True
            stats["sessions_flushed"] = self._sessions_flushed
            stats["current_session_id"] = self._session_id
            stats["session_buffer_size"] = len(self._session_buffer)
        return stats
