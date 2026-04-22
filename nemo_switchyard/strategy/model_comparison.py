"""Model Comparison strategy for A/B testing between two models."""

import asyncio
import json
import logging
import random
import threading
import time
import uuid as uuid_lib
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openai.types.chat import ChatCompletion, ChatCompletionChunk

from nemo_switchyard.config.model_comparison import (
    NemoSwitchyardModelComparisonStrategyConfig,
)
from nemo_switchyard.config.openai_client import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.core.llm_client import OpenAILLMClient, mask_api_key
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext


logger = logging.getLogger(__name__)


@dataclass
class ComparisonEntry:
    """
    A single model comparison entry for logging.

    Contains the original request, both model responses, and metadata
    for offline comparison analysis.
    """

    uuid: str
    timestamp: str
    request: dict[str, Any] = field(default_factory=dict)
    base_response: dict[str, Any] = field(default_factory=dict)
    comparison_response: dict[str, Any] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    base_model: str = ""
    comparison_model: str = ""
    is_streaming: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "uuid": self.uuid,
            "timestamp": self.timestamp,
            "request": self.request,
            "base_response": self.base_response,
            "comparison_response": self.comparison_response,
            "latency_ms": self.latency_ms,
            "base_model": self.base_model,
            "comparison_model": self.comparison_model,
            "is_streaming": self.is_streaming,
            "error": self.error,
        }


class ComparisonStreamWrapper:
    """
    Wrapper for async streaming responses that accumulates content.

    This wrapper yields chunks unchanged while accumulating the full
    response content for logging after the stream completes.
    """

    def __init__(
        self,
        stream: AsyncIterator[ChatCompletionChunk],
        model_name: str,
    ) -> None:
        self._stream = stream
        self._model_name = model_name
        self._chunks: list[ChatCompletionChunk] = []
        self._content: str = ""
        self._tool_calls: list[dict[str, Any]] = []
        self._usage: dict[str, int] | None = None
        self._finished = False
        self._finish_reason: str | None = None

    async def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        """Iterate over the stream, accumulating content."""
        try:
            async for chunk in self._stream:
                self._chunks.append(chunk)
                self._accumulate_chunk(chunk)
                yield chunk
        finally:
            self._finished = True

    def _accumulate_chunk(self, chunk: ChatCompletionChunk) -> None:
        """Accumulate content from a streaming chunk."""
        if not chunk.choices:
            # Check for usage in final chunk
            if hasattr(chunk, "usage") and chunk.usage:
                self._usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens or 0,
                    "completion_tokens": chunk.usage.completion_tokens or 0,
                    "total_tokens": chunk.usage.total_tokens or 0,
                }
            return

        choice = chunk.choices[0]
        delta = choice.delta

        # Accumulate text content
        if delta and delta.content:
            self._content += delta.content

        # Accumulate tool calls
        if delta and delta.tool_calls:
            for tc in delta.tool_calls:
                tc_dict = {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name if tc.function else None,
                        "arguments": tc.function.arguments if tc.function else None,
                    }
                    if tc.function
                    else None,
                }
                # Merge with existing tool call if same index
                if tc.index is not None and tc.index < len(self._tool_calls):
                    existing = self._tool_calls[tc.index]
                    if tc_dict.get("id"):
                        existing["id"] = tc_dict["id"]
                    if tc_dict.get("function"):
                        if existing.get("function") and tc_dict["function"].get("arguments"):
                            existing["function"]["arguments"] = (
                                existing["function"].get("arguments", "") + tc_dict["function"]["arguments"]
                            )
                        elif tc_dict["function"].get("name"):
                            existing["function"] = tc_dict["function"]
                else:
                    self._tool_calls.append(tc_dict)

        # Capture finish reason
        if choice.finish_reason:
            self._finish_reason = choice.finish_reason

    def get_accumulated_response(self) -> dict[str, Any]:
        """Get the accumulated response data for logging."""
        response_data: dict[str, Any] = {
            "content": self._content,
            "model": self._model_name,
            "finish_reason": self._finish_reason,
        }

        if self._tool_calls:
            response_data["tool_calls"] = self._tool_calls

        if self._usage:
            response_data["usage"] = self._usage

        return response_data

    @property
    def is_finished(self) -> bool:
        return self._finished


async def _consume_stream_to_completion(
    stream: AsyncIterator[ChatCompletionChunk],
    model_name: str,
) -> dict[str, Any]:
    """Consume an entire stream and return accumulated response data."""
    wrapper = ComparisonStreamWrapper(stream, model_name)
    async for _ in wrapper:
        pass  # Just consume the stream
    return wrapper.get_accumulated_response()


class NemoSwitchyardModelComparisonStrategy(NemoSwitchyardStrategy):
    """
    Strategy that performs A/B testing between two models.

    This strategy randomly samples a percentage of traffic to send to both
    a base model and a comparison model. The base model's response is always
    returned to the user, while both responses are logged for offline
    comparison analysis.

    Features:
    - Configurable sampling rate (e.g., 10% of traffic)
    - Parallel API calls to both models
    - JSONL logging with buffering for performance
    - Support for both streaming and non-streaming responses
    - Latency tracking for both models

    Example:
        ```python
        config = NemoSwitchyardModelComparisonStrategyConfig(
            base_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
                api_key="...", model="gpt-4o"
            ),
            comparison_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
                api_key="...", model="llama-3.1-70b"
            ),
            sampling_rate=0.1,  # 10% of traffic
        )
        strategy = NemoSwitchyardModelComparisonStrategy(config)
        ```

    Note: This strategy should be placed after RequestBufferStrategy in the chain
    to have access to the original request in ctx.metadata["original_request"].
    """

    def __init__(
        self,
        config: NemoSwitchyardModelComparisonStrategyConfig,
    ) -> None:
        """
        Initialize the Model Comparison strategy.

        Args:
            config: Strategy configuration with model configs and sampling settings.
        """
        self.config = config
        self.log_dir = Path(config.log_dir)

        self._base_backend = self._create_backend(config.base_model_config)
        self._comparison_backend = self._create_backend(config.comparison_model_config)

        # Buffering for log entries
        self._buffer: list[ComparisonEntry] = []
        self._lock = threading.Lock()

        # Stats tracking
        self._total_requests = 0
        self._sampled_requests = 0
        self._entries_logged = 0
        self._entries_flushed = 0

        # Background flush task
        self._flush_task: asyncio.Task | None = None
        self._running = False

        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Model Comparison initialized: "
            f"base_model={config.base_model_config.model or '<from request>'}, "
            f"comparison_model={config.comparison_model_config.model or '<from request>'}, "
            f"sampling_rate={config.sampling_rate * 100:.1f}%, "
            f"log_dir={self.log_dir}"
        )

    @staticmethod
    def _create_backend(config: NemoSwitchyardOpenAIClientStrategyConfig) -> OpenAILLMClient:
        """Create an OpenAI backend from a client config."""
        logger.debug(
            "Creating backend: base_url=%s, model=%s, api_key=%s",
            config.base_url,
            config.model or "<from request>",
            mask_api_key(config.api_key),
        )
        return OpenAILLMClient(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    def _should_sample(self) -> bool:
        """Determine if this request should be sampled for comparison."""
        return random.random() < self.config.sampling_rate

    def _prepare_request(
        self,
        data: dict[str, Any],
        model_config: NemoSwitchyardOpenAIClientStrategyConfig,
    ) -> dict[str, Any]:
        """Prepare request data with model override if configured."""
        request_data = data.copy()

        # Override model if configured
        if model_config.model:
            request_data["model"] = model_config.model

        # Validate model is present
        if not request_data.get("model"):
            raise ValueError(
                "No model specified. Either configure a model in the strategy config "
                "or ensure the incoming request includes a 'model' field."
            )

        # Add stream_options for streaming if configured
        if request_data.get("stream") and model_config.include_stream_usage:
            stream_options = request_data.get("stream_options", {})
            if isinstance(stream_options, dict):
                stream_options["include_usage"] = True
                request_data["stream_options"] = stream_options

        return request_data

    def _get_log_file(self) -> Path:
        """Get the path to the current log file."""
        if self.config.daily_rotation:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            return self.log_dir / f"model_comparison_{date_str}.jsonl"
        return self.log_dir / "model_comparison.jsonl"

    def _truncate_content(self, content: str) -> str:
        """Truncate content if max_content_length is configured."""
        if (
            self.config.max_content_length
            and len(content) > self.config.max_content_length
        ):
            return content[: self.config.max_content_length] + "...[truncated]"
        return content

    def _extract_request_data(self, data: dict[str, Any]) -> dict[str, Any]:
        """Extract relevant request data for logging."""
        request_data: dict[str, Any] = {}

        # Extract messages
        if "messages" in data:
            messages = []
            for msg in data["messages"]:
                msg_dict = {"role": msg.get("role", "")}
                content = msg.get("content", "")
                if isinstance(content, str):
                    msg_dict["content"] = self._truncate_content(content)
                else:
                    msg_dict["content"] = content
                if "tool_calls" in msg:
                    msg_dict["tool_calls"] = msg["tool_calls"]
                if "tool_call_id" in msg:
                    msg_dict["tool_call_id"] = msg["tool_call_id"]
                messages.append(msg_dict)
            request_data["messages"] = messages

        # Extract other relevant fields
        if "tools" in data:
            request_data["tools"] = data["tools"]
        if "tool_choice" in data:
            request_data["tool_choice"] = data["tool_choice"]
        if "temperature" in data:
            request_data["temperature"] = data["temperature"]
        if "max_tokens" in data:
            request_data["max_tokens"] = data["max_tokens"]

        return request_data

    def _extract_response_data(self, response: ChatCompletion) -> dict[str, Any]:
        """Extract response data for logging from a non-streaming response."""
        response_data: dict[str, Any] = {
            "model": response.model,
        }

        if response.choices:
            choice = response.choices[0]
            message = choice.message

            if message.content:
                response_data["content"] = self._truncate_content(message.content)

            if message.tool_calls:
                response_data["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ]

            response_data["finish_reason"] = choice.finish_reason

        if response.usage:
            response_data["usage"] = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return response_data

    def _log_entry(self, entry: ComparisonEntry) -> None:
        """Add entry to buffer and flush if needed."""
        should_flush = False
        with self._lock:
            self._buffer.append(entry)
            self._entries_logged += 1
            should_flush = len(self._buffer) >= self.config.buffer_size

        if should_flush:
            self._flush_sync()

    def _flush_sync(self) -> None:
        """Flush buffer to disk synchronously."""
        with self._lock:
            if not self._buffer:
                return
            entries_to_write = self._buffer.copy()
            self._buffer.clear()

        log_file = self._get_log_file()
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                for entry in entries_to_write:
                    data = entry.to_dict()
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
                    self._entries_flushed += 1
            logger.debug(f"Flushed {len(entries_to_write)} comparison entries to {log_file}")
        except Exception as e:
            logger.error(f"Failed to flush comparison data: {e}")
            # Restore entries on failure
            with self._lock:
                self._buffer = entries_to_write + self._buffer

    async def _flush_async(self) -> None:
        """Flush buffer to disk asynchronously."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._flush_sync)

    async def _background_flush(self) -> None:
        """Background task for periodic flushing."""
        while self._running:
            await asyncio.sleep(self.config.flush_interval)
            await self._flush_async()

    async def start(self) -> None:
        """Start the background flush task."""
        self._running = True
        self._flush_task = asyncio.create_task(self._background_flush())
        logger.info("Model Comparison background flush task started")

    async def stop(self) -> None:
        """Stop the background flush task and flush remaining entries."""
        self._running = False
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        self._flush_sync()
        logger.info(
            f"Model Comparison stopped. Total: {self._total_requests} requests, "
            f"{self._sampled_requests} sampled, {self._entries_flushed} logged"
        )

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Sync: Process the request, optionally comparing models.

        For sync processing, comparison is done sequentially due to
        sync limitations. Use aprocess for parallel comparison.

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI format.

        Returns:
            The response from the base model.
        """
        self._total_requests += 1
        should_compare = self._should_sample()

        # Prepare base request
        base_request = self._prepare_request(data, self.config.base_model_config)
        base_model = base_request.get("model", "<unknown>")
        is_streaming = base_request.get("stream", False)

        # For streaming in sync mode, we can't easily run comparison in background
        # So we only compare non-streaming requests in sync mode
        if is_streaming or not should_compare:
            if should_compare and is_streaming:
                logger.debug(
                    "Skipping comparison for streaming request in sync mode. "
                    "Use aprocess for streaming comparison support."
                )
            response = self._base_backend.completion(**base_request)
            return response

        self._sampled_requests += 1
        logger.debug("Sampling request for comparison (sync, non-streaming)")

        start_time = time.time()
        base_response = self._base_backend.completion(**base_request)
        base_latency = (time.time() - start_time) * 1000

        comparison_request = self._prepare_request(
            data, self.config.comparison_model_config
        )
        comparison_model = comparison_request.get("model", "<unknown>")

        comparison_response_data: dict[str, Any] = {}
        comparison_latency: float = 0
        error_msg: str | None = None

        try:
            start_time = time.time()
            comparison_response = self._comparison_backend.completion(
                **comparison_request
            )
            comparison_latency = (time.time() - start_time) * 1000
            comparison_response_data = self._extract_response_data(comparison_response)
        except Exception as e:
            error_msg = f"Comparison model error: {type(e).__name__}: {e}"
            logger.warning(error_msg)

        # Get original request data for logging
        request_kwargs = ctx.metadata.get("original_request") or data
        request_data = self._extract_request_data(request_kwargs)

        # Create and log entry
        entry = ComparisonEntry(
            uuid=str(uuid_lib.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            request=request_data,
            base_response=self._extract_response_data(base_response),
            comparison_response=comparison_response_data,
            latency_ms={"base": base_latency, "comparison": comparison_latency},
            base_model=base_model,
            comparison_model=comparison_model,
            is_streaming=False,
            error=error_msg,
        )
        self._log_entry(entry)

        return base_response

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Async: Process the request, optionally comparing models.

        For async processing, comparison calls are made in parallel
        for better performance. Streaming responses are also supported.

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI format.

        Returns:
            The response from the base model (streaming or non-streaming).
        """
        self._total_requests += 1
        should_compare = self._should_sample()

        # Prepare requests
        base_request = self._prepare_request(data, self.config.base_model_config)
        base_model = base_request.get("model", "<unknown>")
        is_streaming = base_request.get("stream", False)

        if not should_compare:
            response = await self._base_backend.acompletion(**base_request)
            return response

        self._sampled_requests += 1

        comparison_request = self._prepare_request(
            data, self.config.comparison_model_config
        )
        comparison_model = comparison_request.get("model", "<unknown>")

        if is_streaming:
            return await self._aprocess_streaming_comparison(
                ctx, data, base_request, comparison_request, base_model, comparison_model
            )
        else:
            return await self._aprocess_non_streaming_comparison(
                ctx, data, base_request, comparison_request, base_model, comparison_model
            )

    async def _aprocess_non_streaming_comparison(
        self,
        ctx: "ProxyContext",
        original_data: dict[str, Any],
        base_request: dict[str, Any],
        comparison_request: dict[str, Any],
        base_model: str,
        comparison_model: str,
    ) -> ChatCompletion:
        """Handle non-streaming comparison with parallel calls."""
        logger.debug("Sampling request for comparison (async, non-streaming)")

        # Get original request data for logging
        request_kwargs = ctx.metadata.get("original_request") or original_data
        request_data = self._extract_request_data(request_kwargs)

        # Call both models in parallel
        async def call_base():
            t = time.time()
            resp = await self._base_backend.acompletion(**base_request)
            return resp, (time.time() - t) * 1000

        async def call_comparison():
            t = time.time()
            try:
                resp = await self._comparison_backend.acompletion(
                    **comparison_request
                )
                return resp, (time.time() - t) * 1000, None
            except Exception as e:
                return None, (time.time() - t) * 1000, f"{type(e).__name__}: {e}"

        # Apply timeout to comparison if configured
        if self.config.comparison_timeout:
            comparison_coro = asyncio.wait_for(
                call_comparison(), timeout=self.config.comparison_timeout
            )
        else:
            comparison_coro = call_comparison()

        try:
            (base_response, base_latency), comparison_result = await asyncio.gather(
                call_base(), comparison_coro
            )
            comparison_response, comparison_latency, error_msg = comparison_result
        except asyncio.TimeoutError:
            # Comparison timed out, but we still have base result
            (base_response, base_latency) = await call_base()
            comparison_response = None
            comparison_latency = self.config.comparison_timeout * 1000
            error_msg = f"Comparison model timed out after {self.config.comparison_timeout}s"
            logger.warning(error_msg)

        # Extract response data
        comparison_response_data = (
            self._extract_response_data(comparison_response)
            if comparison_response
            else {}
        )

        # Create and log entry
        entry = ComparisonEntry(
            uuid=str(uuid_lib.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            request=request_data,
            base_response=self._extract_response_data(base_response),
            comparison_response=comparison_response_data,
            latency_ms={"base": base_latency, "comparison": comparison_latency},
            base_model=base_model,
            comparison_model=comparison_model,
            is_streaming=False,
            error=error_msg,
        )
        self._log_entry(entry)

        return base_response

    async def _aprocess_streaming_comparison(
        self,
        ctx: "ProxyContext",
        original_data: dict[str, Any],
        base_request: dict[str, Any],
        comparison_request: dict[str, Any],
        base_model: str,
        comparison_model: str,
    ) -> Any:
        """
        Handle streaming comparison.

        Returns the base model stream to the user while consuming
        the comparison stream in the background for logging.
        """
        logger.debug("Sampling request for comparison (async, streaming)")

        if not self.config.include_streaming_content:
            # User doesn't want streaming content logged, skip comparison
            return await self._base_backend.acompletion(**base_request)

        # Get original request data for logging
        request_kwargs = ctx.metadata.get("original_request") or original_data
        request_data = self._extract_request_data(request_kwargs)

        # Start both streams
        start_time = time.time()

        base_stream = await self._base_backend.acompletion(
            **base_request
        )

        # Wrap base stream to accumulate content while yielding to user
        base_wrapper = ComparisonStreamWrapper(base_stream, base_model)

        # Start comparison stream consumption in background
        comparison_task = asyncio.create_task(
            self._consume_comparison_stream(
                comparison_request, comparison_model, start_time
            )
        )

        # Create a wrapper that logs when both streams complete
        return StreamingComparisonWrapper(
            base_wrapper=base_wrapper,
            comparison_task=comparison_task,
            request_data=request_data,
            base_model=base_model,
            comparison_model=comparison_model,
            start_time=start_time,
            log_callback=self._log_entry,
        )

    async def _consume_comparison_stream(
        self,
        comparison_request: dict[str, Any],
        comparison_model: str,
        start_time: float,
    ) -> tuple[dict[str, Any], float, str | None]:
        """Consume the comparison stream and return accumulated data."""
        try:
            comparison_stream = (
                await self._comparison_backend.acompletion(
                    **comparison_request
                )
            )
            response_data = await _consume_stream_to_completion(
                comparison_stream, comparison_model
            )
            latency = (time.time() - start_time) * 1000
            return response_data, latency, None
        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"
            logger.warning(f"Comparison stream error: {error_msg}")
            return {}, (time.time() - start_time) * 1000, error_msg

    def flush(self) -> None:
        """Manually flush the buffer to disk."""
        self._flush_sync()

    def get_stats(self) -> dict[str, Any]:
        """Get statistics about the comparison strategy."""
        return {
            "total_requests": self._total_requests,
            "sampled_requests": self._sampled_requests,
            "sampling_rate": self.config.sampling_rate,
            "effective_rate": (
                self._sampled_requests / self._total_requests
                if self._total_requests > 0
                else 0
            ),
            "entries_logged": self._entries_logged,
            "entries_flushed": self._entries_flushed,
            "buffer_size": len(self._buffer),
            "log_dir": str(self.log_dir),
            "log_file": str(self._get_log_file()),
            "base_model": self.config.base_model_config.model or "<from request>",
            "comparison_model": self.config.comparison_model_config.model or "<from request>",
        }


class StreamingComparisonWrapper:
    """
    Async iterator wrapper that logs comparison when both streams complete.

    This wrapper yields chunks from the base stream unchanged while
    tracking when both streams have finished to log the comparison entry.
    """

    def __init__(
        self,
        base_wrapper: ComparisonStreamWrapper,
        comparison_task: asyncio.Task,
        request_data: dict[str, Any],
        base_model: str,
        comparison_model: str,
        start_time: float,
        log_callback: Any,
    ) -> None:
        self._base_wrapper = base_wrapper
        self._comparison_task = comparison_task
        self._request_data = request_data
        self._base_model = base_model
        self._comparison_model = comparison_model
        self._start_time = start_time
        self._log_callback = log_callback
        self._logged = False
        # Cache the iterator — ComparisonStreamWrapper.__aiter__ is a generator
        # function, so each call creates a new generator. We must iterate one
        # instance to consume the underlying stream correctly.
        self._iter = self._base_wrapper.__aiter__()

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = await self._iter.__anext__()
            return chunk
        except StopAsyncIteration:
            # Base stream finished, log comparison
            await self._log_comparison()
            raise
        except BaseException:
            # On any other error (including CancelledError from client
            # disconnect), cancel the background comparison task so it
            # doesn't leak.
            self._cancel_comparison_task()
            raise

    async def aclose(self) -> None:
        """Cancel the background comparison task and clean up.

        Called automatically by async-for when the consumer breaks out
        of the loop or when the framework tears down the response stream
        (e.g. client disconnect).
        """
        self._cancel_comparison_task()

    def _cancel_comparison_task(self) -> None:
        """Cancel the comparison task if it is still running."""
        if self._comparison_task and not self._comparison_task.done():
            self._comparison_task.cancel()
            logger.debug("Cancelled orphaned comparison task")

    async def _log_comparison(self) -> None:
        """Log the comparison entry after both streams complete."""
        if self._logged:
            return
        self._logged = True

        base_latency = (time.time() - self._start_time) * 1000
        base_response_data = self._base_wrapper.get_accumulated_response()

        # Wait for comparison task to complete (with a reasonable timeout)
        try:
            comparison_response_data, comparison_latency, error_msg = (
                await asyncio.wait_for(self._comparison_task, timeout=30.0)
            )
        except asyncio.TimeoutError:
            self._cancel_comparison_task()
            comparison_response_data = {}
            comparison_latency = 30000
            error_msg = "Comparison stream timed out"
        except Exception as e:
            comparison_response_data = {}
            comparison_latency = 0
            error_msg = f"Comparison task error: {type(e).__name__}: {e}"

        entry = ComparisonEntry(
            uuid=str(uuid_lib.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            request=self._request_data,
            base_response=base_response_data,
            comparison_response=comparison_response_data,
            latency_ms={"base": base_latency, "comparison": comparison_latency},
            base_model=self._base_model,
            comparison_model=self._comparison_model,
            is_streaming=True,
            error=error_msg,
        )
        self._log_callback(entry)
