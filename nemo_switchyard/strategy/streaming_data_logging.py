"""Streaming Data Logging strategy for capturing streaming responses."""

import atexit
import json
import logging
import queue
import threading
import time
import uuid as uuid_lib
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nemo_switchyard.config.streaming_data_logging import (
    LogFormatterType,
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.log_format import (
    LogFormatter,
    LogFormatterInput,
    MessageHistoryFormatter,
    PairFormatter,
)
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext


logger = logging.getLogger(__name__)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Get attribute or key from an object or dict (chunks may be either)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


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

        # Daemon thread so the process can exit even if callers forget to call
        # shutdown(). The atexit handler still runs first and joins with a
        # timeout to flush pending entries; daemon=True just ensures a leaked
        # writer can never block interpreter shutdown.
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
        log_callback: Callable[["ProxyContext", str, list[dict[str, Any]], dict[str, int], str | None, list[str] | None, float], None],
        max_content_length: int | None = None,
    ) -> None:
        """
        Initialize the streaming response wrapper.

        Args:
            stream: The original AsyncStream from the LLM client.
            ctx: The proxy context with request metadata.
            log_callback: Function to call with accumulated content when stream ends.
                          Signature: (ctx, content, tool_calls, usage, reasoning_content)
            max_content_length: Max content length before truncation.
        """
        self._stream = stream
        self._ctx = ctx
        self._log_callback = log_callback
        self._max_content_length = max_content_length
        self._start_time = time.monotonic()

        # Accumulated data
        self._accumulated_content = ""
        self._accumulated_reasoning_content = ""
        self._tool_calls: list[dict[str, Any]] = []
        self._finish_reason: str | None = None
        self._usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        # Track if we've already logged (to avoid double logging)
        self._logged = False

        # Accumulation errors: recorded so the trace entry can flag partial data.
        self._accumulation_errors: list[str] = []

    def _accumulate_chunk(self, chunk: Any) -> None:
        """Extract and accumulate content from a streaming chunk.

        Chunks may be either objects (e.g. OpenAI SDK ChatCompletionChunk) or dicts
        (e.g. from other backends or after JSON parse). Use _get() so both work.
        """
        try:
            # Capture usage from the final chunk (when stream_options.include_usage=True)
            usage = _get(chunk, "usage")
            if usage:
                self._usage["prompt_tokens"] = _get(usage, "prompt_tokens") or 0
                self._usage["completion_tokens"] = _get(usage, "completion_tokens") or 0
                self._usage["total_tokens"] = _get(usage, "total_tokens") or 0

            choices = _get(chunk, "choices")
            if not choices or not isinstance(choices, (list, tuple)):
                return

            choice = choices[0] if choices else None
            if choice is None:
                return

            delta = _get(choice, "delta")

            if delta:
                # Accumulate text content
                content = _get(delta, "content")
                if content:
                    self._accumulated_content += str(content)

                # Accumulate reasoning content (for models that support it, e.g., o1)
                reasoning_content = _get(delta, "reasoning_content")
                if reasoning_content:
                    self._accumulated_reasoning_content += str(reasoning_content)

                # Accumulate tool calls
                tool_calls = _get(delta, "tool_calls")
                if tool_calls:
                    for tc in tool_calls:
                        func = _get(tc, "function")
                        tc_dict = {
                            "id": _get(tc, "id"),
                            "type": _get(tc, "type") or "function",
                            "function": {
                                "name": _get(func, "name") if func else None,
                                "arguments": _get(func, "arguments") or "",
                            },
                        }
                        # Merge with existing tool call if same index
                        index = _get(tc, "index")
                        if index is None:
                            index = len(self._tool_calls)
                        if index < len(self._tool_calls):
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
            finish_reason = _get(choice, "finish_reason")
            if finish_reason:
                self._finish_reason = finish_reason

        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"
            logger.warning("Error accumulating streaming chunk: %s", error_msg)
            self._accumulation_errors.append(error_msg)

    def _do_log(self) -> None:
        """Log the accumulated content (called once when stream ends)."""
        if self._logged:
            return
        self._logged = True

        # Truncate if needed
        content = self._accumulated_content
        if self._max_content_length and len(content) > self._max_content_length:
            content = content[: self._max_content_length] + "...[truncated]"

        # Get reasoning content (None if empty)
        reasoning_content = self._accumulated_reasoning_content or None

        duration_ms = round((time.monotonic() - self._start_time) * 1000, 1)

        try:
            self._log_callback(
                self._ctx, content, self._tool_calls, self._usage, reasoning_content,
                self._accumulation_errors or None, duration_ms,
            )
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
            # Log only when stream ends normally so we have full accumulated content/tool_calls.
            # Do not log in finally: that would run after every chunk and log after the first
            # (often empty), causing response.choices[0].message to be null in trace files.
            self._do_log()
            raise
        except BaseException:
            # Log partial content on client disconnect or other exception so we capture something
            if not self._logged:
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

    Supports two processor types:
    - MESSAGE_HISTORY: Logs full conversation history in current format (default)
    - PAIR: Logs request-response pairs in OpenCode trace format

    Example:

    ```python
    # Default (message history format)
    config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
        log_dir="./streaming_logs",
    )

    # Pair format (OpenCode trace format)
    config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
        log_dir="./streaming_logs",
        processor_type="pair",
        session_id="my-session-123",
        provider_id="openai",
        agent="code-assistant",
    )

    strategies = [
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardStreamingDataLoggingStrategy(config),
    ]
    ```
    """

    def __init__(
        self,
        config: NemoSwitchyardStreamingDataLoggingStrategyConfig | None = None,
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

        # Deferred logging: when a response has tool_calls, hold the trace
        # until the next request from the same session brings tool results.
        # Key = session_id, value = processed entry dict.
        self._pending_entries: dict[str, dict[str, Any]] = {}

        # Create the processor based on config
        self._processor = self._create_processor()

        logger.info(
            f"Streaming Data Logging initialized. Output: {self.log_dir}, "
            f"Processor: {config.processor_type}"
        )

    def _create_processor(self) -> LogFormatter:
        """
        Create the appropriate processor based on config.

        Returns:
            A LogFormatter instance.
        """
        processor_type = self.config.get_processor_type_enum()

        if processor_type == LogFormatterType.PAIR:
            # PairFormatter gets session_id dynamically from each request
            # via the _proxy_session_id field (set from proxy_x_session_id header)
            return PairFormatter(
                provider_id=self.config.provider_id,
                agent=self.config.agent,
                include_system_info=self.config.include_system_info,
                max_content_length=self.config.max_content_length,
            )
        else:
            return MessageHistoryFormatter(
                include_system_prompt=self.config.include_system_prompt,
                include_tool_calls=self.config.include_tool_calls,
                max_content_length=self.config.max_content_length,
            )

    @staticmethod
    def _extract_trailing_tool_results(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        """Walk messages from the end and collect consecutive ``role: "tool"`` messages.

        Returns a list of ``{"tool_call_id": ..., "content": ...}`` dicts in
        the original (chronological) order.
        """
        results: list[dict[str, str]] = []
        for msg in reversed(messages):
            if msg.get("role") == "tool":
                results.append(
                    {
                        "tool_call_id": msg.get("tool_call_id", ""),
                        "content": msg.get("content", ""),
                    }
                )
            else:
                break
        results.reverse()
        return results

    def _log_streaming_response(
        self,
        ctx: "ProxyContext",
        accumulated_content: str,
        tool_calls: list[dict[str, Any]],
        usage: dict[str, int],
        reasoning_content: str | None = None,
        accumulation_errors: list[str] | None = None,
        duration_ms: float = 0.0,
    ) -> None:
        """
        Log the streaming response after accumulation.

        This is called by StreamingResponseWrapper when the stream ends.

        If the response contains tool_calls *and* the request was marked with
        ``_proxy_defer_tool_results`` (set by the Responses API endpoint), the
        trace entry is **deferred** until the next request from the same
        session arrives (which will carry the tool results).  Chat Completions
        clients already include tool results in the message history, so their
        traces are always written immediately.

        Args:
            ctx: The proxy context with request metadata.
            accumulated_content: The accumulated assistant response content.
            tool_calls: List of tool calls made by the assistant.
            usage: Token usage dict with prompt_tokens, completion_tokens, total_tokens.
            reasoning_content: The accumulated reasoning content (for models like o1).
        """
        # Get original request from context
        request = ctx.metadata.get("original_request") or {}
        session_id = request.get("_proxy_session_id")
        defer_tool_results = request.get("_proxy_defer_tool_results", False)

        # --- flush pending entry for this session (previous tool_calls turn) ---
        if session_id and session_id in self._pending_entries:
            pending = self._pending_entries.pop(session_id)
            messages = request.get("messages") or []
            tool_results = self._extract_trailing_tool_results(messages)
            if tool_results:
                pending["tool_results"] = tool_results
            self._write_entry(pending)

        # Create processor input
        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content=accumulated_content,
            tool_calls=tool_calls,
            usage=usage,
            original_request=request,
            reasoning_content=reasoning_content,
        )

        # Process current response
        entry = self._processor.process(input_data)

        # Enrich trace with routing metadata if available
        routing_meta = ctx.metadata.get("_routing")
        if routing_meta:
            entry["routing"] = routing_meta

        entry["duration_ms"] = duration_ms

        # Flag partial data so downstream consumers know the trace is incomplete
        if accumulation_errors:
            entry["accumulation_errors"] = accumulation_errors

        # --- defer or write immediately ---
        # Only defer for Responses API clients (Codex) where tool results
        # arrive in a separate follow-up request.  Chat Completions clients
        # (opencode, claude) already include tool results in message history.
        if tool_calls and session_id and defer_tool_results:
            # Flush any existing pending entry for this session before storing the
            # new one, so a second tool-call response never silently drops the first.
            if session_id in self._pending_entries:
                logger.warning(
                    "Flushing unreceived pending entry for session %s before overwrite",
                    session_id,
                )
                self._write_entry(self._pending_entries.pop(session_id))
            self._pending_entries[session_id] = entry
            logger.debug(
                "Deferred trace for session %s (has %d tool_calls)",
                session_id,
                len(tool_calls),
            )
        else:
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

    def _log_non_streaming_response(self, ctx: "ProxyContext", response: Any) -> None:
        """
        Log a non-streaming completion response (e.g. when client sends stream=False).

        Extracts content, tool_calls, and usage from the response object and
        calls the same processor as streaming responses.
        """
        try:
            content = ""
            tool_calls_list: list[dict[str, Any]] = []
            usage_dict: dict[str, int] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
            reasoning_content: str | None = None

            choices = getattr(response, "choices", None) if not isinstance(response, dict) else response.get("choices")
            if choices:
                first = choices[0] if isinstance(choices, (list, tuple)) else None
                msg = getattr(first, "message", None) if first is not None and not isinstance(first, dict) else (first.get("message") if isinstance(first, dict) else None)
                if msg:
                    content = (getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)) or ""
                    reasoning_content = getattr(msg, "reasoning_content", None) if not isinstance(msg, dict) else msg.get("reasoning_content") or None
                    tcs = getattr(msg, "tool_calls", None) if not isinstance(msg, dict) else msg.get("tool_calls")
                    if tcs:
                        for tc in tcs:
                            fn = getattr(tc, "function", None) if not isinstance(tc, dict) else tc.get("function", {})
                            tc_dict = {
                                "id": getattr(tc, "id", None) if not isinstance(tc, dict) else tc.get("id"),
                                "type": getattr(tc, "type", "function") if not isinstance(tc, dict) else tc.get("type", "function"),
                                "function": {
                                    "name": getattr(fn, "name", None) if fn and not isinstance(fn, dict) else (fn.get("name") if isinstance(fn, dict) else None),
                                    "arguments": getattr(fn, "arguments", "") if fn and not isinstance(fn, dict) else (fn.get("arguments", "") if isinstance(fn, dict) else ""),
                                },
                            }
                            tool_calls_list.append(tc_dict)

            usage_attr = getattr(response, "usage", None) if not isinstance(response, dict) else response.get("usage")
            if usage_attr:
                u = usage_attr
                usage_dict["prompt_tokens"] = (getattr(u, "prompt_tokens", 0) or 0) if not isinstance(u, dict) else u.get("prompt_tokens", 0)
                usage_dict["completion_tokens"] = (getattr(u, "completion_tokens", 0) or 0) if not isinstance(u, dict) else u.get("completion_tokens", 0)
                usage_dict["total_tokens"] = (getattr(u, "total_tokens", 0) or 0) if not isinstance(u, dict) else u.get("total_tokens", 0)

            self._log_streaming_response(
                ctx, content, tool_calls_list, usage_dict, reasoning_content,
                duration_ms=0.0,
            )
        except Exception as e:
            logger.warning(f"Failed to log non-streaming response: {e}")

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

        # Non-streaming response: log it then pass through unchanged
        choices = getattr(data, "choices", None) if not isinstance(data, dict) else data.get("choices")
        if choices:
            self._log_non_streaming_response(ctx, data)
        return data

    def flush(self, timeout: float = 5.0) -> None:
        """
        Flush pending entries by waiting for the write queue to drain.

        Deferred entries (waiting for tool results) are written as-is
        since no follow-up request will arrive.

        Args:
            timeout: Maximum time to wait for pending writes to complete.
        """
        # Flush deferred entries that are waiting for tool results
        for session_id in list(self._pending_entries):
            entry = self._pending_entries.pop(session_id)
            self._write_entry(entry)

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
        Deferred entries are written without tool_results since no follow-up
        will arrive.

        Args:
            timeout: Maximum time to wait for pending writes to complete.
        """
        # Flush deferred entries before shutting down the writer
        for session_id in list(self._pending_entries):
            entry = self._pending_entries.pop(session_id)
            self._write_entry(entry)

        self._writer.shutdown(timeout=timeout)

    def get_stats(self) -> dict[str, Any]:
        """Get logging statistics."""
        return {
            "entries_logged": self._writer.get_entries_logged(),
            "entries_dropped": self._writer.get_entries_dropped(),
            "queue_size": self._writer.get_queue_size(),
            "max_queue_size": BackgroundFileWriter.MAX_QUEUE_SIZE,
            "pending_deferred": len(self._pending_entries),
            "log_dir": str(self.log_dir),
            "processor_type": self.config.processor_type,
        }
