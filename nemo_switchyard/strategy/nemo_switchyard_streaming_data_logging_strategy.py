"""Streaming Data Logging strategy for capturing streaming responses."""

import atexit
import json
import logging
import queue
import threading
import time
import uuid as uuid_lib
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Optional

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy
from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import (
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)

if TYPE_CHECKING:
    from nemo_switchyard.proxy_context import ProxyContext


logger = logging.getLogger(__name__)


class BackgroundFileWriter:
    """
    Background thread that writes entries to files in sequence.

    Uses a queue to receive entries and writes them in FIFO order,
    ensuring chronological ordering is preserved even when multiple
    streams complete concurrently.
    """

    # Max queue size to prevent unbounded memory growth
    # If queue is full, new entries will block until space is available
    MAX_QUEUE_SIZE = 1000

    def __init__(self, log_dir: Path) -> None:
        """
        Initialize the background writer.

        Args:
            log_dir: Directory to write log files to.
        """
        self._log_dir = log_dir
        # Use bounded queue to prevent memory exhaustion under heavy load
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self.MAX_QUEUE_SIZE)
        self._entries_logged = 0
        self._entries_dropped = 0
        self._shutdown = False
        self._lock = threading.Lock()

        # Start the background writer thread
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()

        # Register shutdown handler to flush remaining entries
        atexit.register(self.shutdown)

    def _get_log_file(self) -> Path:
        """
        Get the log file path for a trace.

        Naming convention: {timestamp}_trace_{trace_id}_{suffix}.json
        Example: 2026-01-23T19-51-22-407Z_trace_mkraqggc_07ls1a01.json
        """
        # ISO timestamp with dashes instead of colons (file-safe)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%f")[:-3] + "Z"
        # Generate trace and suffix IDs
        trace_id = str(uuid_lib.uuid4())[:8]
        suffix_id = str(uuid_lib.uuid4())[:8]
        return self._log_dir / f"{timestamp}_trace_{trace_id}_{suffix_id}.json"

    def _writer_loop(self) -> None:
        """Background thread loop that processes the write queue."""
        while True:
            try:
                # Block waiting for next entry (with timeout to check shutdown)
                entry = self._queue.get(timeout=0.5)

                if entry is None:
                    # Shutdown signal received
                    logger.debug("Background writer received shutdown signal")
                    break

                # Write the entry to a file
                self._write_entry_to_file(entry)
                self._queue.task_done()

            except queue.Empty:
                # Check if we should shutdown
                if self._shutdown:
                    break
                continue
            except Exception as e:
                logger.error(f"Error in background writer loop: {e}")

    def _write_entry_to_file(self, entry: dict[str, Any]) -> None:
        """Write a single entry to its own JSON file."""
        log_file = self._get_log_file()
        try:
            with open(log_file, "w", encoding="utf-8") as f:
                json.dump(entry, f, ensure_ascii=False, indent=2)
            with self._lock:
                self._entries_logged += 1
            logger.info(f"Wrote trace to {log_file}")
        except Exception as e:
            logger.error(f"Failed to write trace data to {log_file}: {e}")

    def enqueue(self, entry: dict[str, Any]) -> None:
        """
        Add an entry to the write queue.

        Entries are written in the order they are enqueued (FIFO).
        If the queue is full, the entry is dropped with a warning.

        Args:
            entry: The trace entry to write.
        """
        if self._shutdown:
            logger.warning("Cannot enqueue entry - writer is shutting down")
            return
        try:
            # Non-blocking put with timeout to avoid deadlock
            self._queue.put(entry, block=True, timeout=1.0)
            logger.debug(f"Enqueued trace entry (queue size: {self._queue.qsize()})")
        except queue.Full:
            with self._lock:
                self._entries_dropped += 1
            logger.warning(
                f"Write queue full (max={self.MAX_QUEUE_SIZE}), dropping trace entry. "
                f"Total dropped: {self._entries_dropped}. Consider increasing disk I/O capacity."
            )

    def shutdown(self, timeout: float = 5.0) -> None:
        """
        Shutdown the background writer, flushing remaining entries.

        Args:
            timeout: Maximum time to wait for pending writes to complete.
        """
        if self._shutdown:
            return

        self._shutdown = True
        logger.info("Shutting down background writer...")

        # Send shutdown signal
        self._queue.put(None)

        # Wait for thread to finish (with timeout)
        self._thread.join(timeout=timeout)

        if self._thread.is_alive():
            logger.warning(
                f"Background writer thread did not finish within {timeout}s. "
                f"Some traces may not have been written."
            )
        else:
            logger.info(f"Background writer shutdown complete. Total entries logged: {self._entries_logged}")

    def get_entries_logged(self) -> int:
        """Get the number of entries successfully logged."""
        with self._lock:
            return self._entries_logged

    def get_entries_dropped(self) -> int:
        """Get the number of entries dropped due to queue overflow."""
        with self._lock:
            return self._entries_dropped

    def get_queue_size(self) -> int:
        """Get the current number of entries waiting to be written."""
        return self._queue.qsize()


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


class NemoSwitchyardStreamingDataLoggingStrategy(NemoSwitchyardStrategy):
    """
    Strategy that logs streaming response data for RL training pipelines.

    This strategy wraps AsyncStream responses to:
    1. Pass through chunks unchanged (transparent to the endpoint)
    2. Accumulate content as chunks flow through
    3. Log the complete conversation when the stream ends

    Trace files are written in a background thread to avoid blocking the
    event loop. Files are written in FIFO order (sequence is preserved).

    For non-streaming responses, it passes through unchanged (use
    NemoSwitchyardRLDataLoggingStrategy for non-streaming logging).

    Example:

    ```python
    config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
        log_dir="./streaming_logs",
    )
    strategies = [
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardStreamingDataLoggingStrategy(config),
    ]
    ```
    """

    def __init__(
        self,
        config: Optional[NemoSwitchyardStreamingDataLoggingStrategyConfig] = None,
    ) -> None:
        """
        Initialize the Streaming Data Logging strategy.

        Args:
            config: Strategy configuration. If None, uses default values.
        """
        if config is None:
            config = NemoSwitchyardStreamingDataLoggingStrategyConfig()

        self.config = config
        self.log_dir = Path(config.log_dir)

        # Ensure log directory exists
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Initialize background writer for non-blocking file I/O
        self._writer = BackgroundFileWriter(self.log_dir)

        logger.info(
            f"Streaming Data Logging initialized. Output: {self.log_dir}"
        )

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

        self._write_entry(entry)

    def _write_entry(self, entry: dict[str, Any]) -> None:
        """
        Enqueue an entry to be written by the background writer.

        Each request/response pair is written to a separate file.
        Files are written in FIFO order (sequence preserved).

        Args:
            entry: The entry to write.
        """
        self._writer.enqueue(entry)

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
        NemoSwitchyardRLDataLoggingStrategy for non-streaming logging.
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

    def flush(self, timeout: float = 5.0) -> None:
        """
        Flush pending entries by waiting for the write queue to drain.

        Args:
            timeout: Maximum time to wait for pending writes to complete.
        """
        # Wait for the queue to be empty
        start_time = datetime.now()
        while self._writer.get_queue_size() > 0:
            elapsed = (datetime.now() - start_time).total_seconds()
            if elapsed >= timeout:
                logger.warning(
                    f"Flush timeout after {timeout}s. "
                    f"Remaining entries in queue: {self._writer.get_queue_size()}"
                )
                break
            # Brief sleep to avoid busy waiting
            time.sleep(0.05)

    def shutdown(self, timeout: float = 5.0) -> None:
        """
        Shutdown the background writer, flushing remaining entries.

        Call this when shutting down the server to ensure all traces are written.

        Args:
            timeout: Maximum time to wait for pending writes to complete.
        """
        self._writer.shutdown(timeout=timeout)

    def get_stats(self) -> dict[str, Any]:
        """Get logging statistics."""
        return {
            "entries_logged": self._writer.get_entries_logged(),
            "entries_dropped": self._writer.get_entries_dropped(),
            "queue_size": self._writer.get_queue_size(),
            "max_queue_size": BackgroundFileWriter.MAX_QUEUE_SIZE,
            "log_dir": str(self.log_dir),
        }
