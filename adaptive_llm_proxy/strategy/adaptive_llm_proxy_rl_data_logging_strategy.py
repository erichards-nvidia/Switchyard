"""RL Data Logging strategy for capturing training data."""

import asyncio
import json
import logging
import threading
import uuid as uuid_lib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from adaptive_llm_proxy.strategy.adaptive_llm_proxy_strategy import AdaptiveLLMProxyStrategy
from adaptive_llm_proxy.adaptive_llm_proxy_rl_data_logging_strategy_config import (
    AdaptiveLLMProxyRLDataLoggingStrategyConfig,
    RLDataFormat,
)

if TYPE_CHECKING:
    from adaptive_llm_proxy.proxy_context import ProxyContext


logger = logging.getLogger(__name__)


@dataclass
class RLDataEntry:
    """
    A single RL training data entry matching the customer template format.

    Template fields:
    - uuid: Unique identifier
    - messages: Full conversation history
    - tools: Tool definitions with schemas
    - tool_choice: Tool choice setting
    - token_count: Token usage breakdown
    - is_valid: Validation flag
    - Optional metadata fields for categorization
    """

    uuid: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: str = "auto"
    token_count: dict[str, int] = field(default_factory=dict)
    is_valid: bool = True

    question_category: Optional[str] = None
    complexity_level: Optional[str] = None
    question: Optional[str] = None
    agent_prompt: Optional[str] = None
    relevance_judge: Optional[dict[str, Any]] = None
    external_repo_judge: Optional[dict[str, Any]] = None

    def to_dict(self, format: RLDataFormat = RLDataFormat.CONVERSATIONAL) -> dict[str, Any]:
        """Convert to the customer template format."""
        result: dict[str, Any] = {}

        if self.question_category is not None:
            result["question_category"] = self.question_category
        if self.complexity_level is not None:
            result["complexity_level"] = self.complexity_level
        if self.question is not None:
            result["question"] = self.question
        if self.agent_prompt is not None:
            result["agent_prompt"] = self.agent_prompt
        if self.relevance_judge is not None:
            result["relevance_judge"] = self.relevance_judge
        if self.external_repo_judge is not None:
            result["external_repo_judge"] = self.external_repo_judge

        result["uuid"] = self.uuid
        result["messages"] = self.messages
        result["tools"] = self.tools
        result["tool_choice"] = self.tool_choice
        result["token_count"] = self.token_count
        result["is_valid"] = self.is_valid

        return result


class AdaptiveLLMProxyRLDataLoggingStrategy(AdaptiveLLMProxyStrategy):
    """
    Strategy that logs request/response data for RL training pipelines.

    This strategy should be placed AFTER the LLM strategy in the chain.
    It receives the response, extracts conversation data, and logs it
    to JSONL files in the customer template format.

    Output format matches:
    {
        "uuid": "...",
        "messages": [...],
        "tools": [...],
        "tool_choice": "auto",
        "token_count": {"prompt_tokens": N, "total_tokens": N, "completion_tokens": N},
        "is_valid": true
    }
    """

    def __init__(
        self,
        config: Optional[AdaptiveLLMProxyRLDataLoggingStrategyConfig] = None,
    ) -> None:
        if config is None:
            config = AdaptiveLLMProxyRLDataLoggingStrategyConfig()

        self.config = config
        self.format = config.get_format_enum()
        self.log_dir = Path(config.log_dir)

        self._buffer: list[RLDataEntry] = []
        self._lock = threading.Lock()

        self._entries_logged = 0
        self._entries_flushed = 0

        self._flush_task: Optional[asyncio.Task] = None
        self._running = False

        self.log_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"RL Data Logging initialized. Output: {self.log_dir}, format: {self.format.value}")

    def _get_log_file(self) -> Path:
        if self.config.daily_rotation:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            return self.log_dir / f"rl_data_{date_str}.jsonl"
        return self.log_dir / "rl_data.jsonl"

    def _truncate_content(self, content: str) -> str:
        if self.config.max_content_length and len(content) > self.config.max_content_length:
            return content[: self.config.max_content_length] + "...[truncated]"
        return content

    def _extract_messages_from_kwargs(self, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract messages from request kwargs, preserving full structure."""
        messages = []
        raw_messages = kwargs.get("messages", [])

        for msg in raw_messages:
            role = msg.get("role", "")

            if role == "system" and not self.config.include_system_prompt:
                continue

            msg_dict: dict[str, Any] = {"role": role}

            content = msg.get("content", "")
            if isinstance(content, str):
                msg_dict["content"] = self._truncate_content(content)
            elif isinstance(content, list):
                msg_dict["content"] = content
            else:
                msg_dict["content"] = content

            if "tool_calls" in msg:
                msg_dict["tool_calls"] = msg["tool_calls"]
            if "tool_call_id" in msg:
                msg_dict["tool_call_id"] = msg["tool_call_id"]
            if "name" in msg:
                msg_dict["name"] = msg["name"]

            messages.append(msg_dict)

        return messages

    def _extract_tools_from_kwargs(self, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract full tool definitions from request kwargs."""
        tools = []
        raw_tools = kwargs.get("tools", [])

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

    def _extract_response_content(self, response: Any) -> str:
        """Extract text content from response."""
        choices = getattr(response, "choices", None)
        if not choices:
            return ""

        choice = choices[0]
        message = getattr(choice, "message", None)
        if not message:
            return ""

        content = getattr(message, "content", None)
        if content:
            return self._truncate_content(content)

        return ""

    def _extract_token_count(self, response: Any) -> dict[str, int]:
        """Extract token counts in the template format."""
        token_count = {
            "prompt_tokens": 0,
            "total_tokens": 0,
            "completion_tokens": 0,
        }

        if response:
            usage = getattr(response, "usage", None)
            if usage:
                token_count["prompt_tokens"] = getattr(usage, "prompt_tokens", 0) or 0
                token_count["completion_tokens"] = getattr(usage, "completion_tokens", 0) or 0
                token_count["total_tokens"] = getattr(usage, "total_tokens", 0) or 0

        return token_count

    def _log_entry(self, entry: RLDataEntry) -> None:
        should_flush = False
        with self._lock:
            self._buffer.append(entry)
            self._entries_logged += 1
            should_flush = len(self._buffer) >= self.config.buffer_size

        # Flush outside the lock to avoid deadlock
        if should_flush:
            self._flush_sync()

    def _flush_sync(self) -> None:
        with self._lock:
            if not self._buffer:
                return
            entries_to_write = self._buffer.copy()
            self._buffer.clear()

        log_file = self._get_log_file()
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                for entry in entries_to_write:
                    data = entry.to_dict(self.format)
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
                    self._entries_flushed += 1
            logger.debug(f"Flushed {len(entries_to_write)} RL entries to {log_file}")
        except Exception as e:
            logger.error(f"Failed to flush RL data: {e}")
            with self._lock:
                self._buffer = entries_to_write + self._buffer

    async def _flush_async(self) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._flush_sync)

    async def _background_flush(self) -> None:
        while self._running:
            await asyncio.sleep(self.config.flush_interval)
            await self._flush_async()

    async def start(self) -> None:
        self._running = True
        self._flush_task = asyncio.create_task(self._background_flush())
        logger.info("RL Data Logging background flush task started")

    async def stop(self) -> None:
        self._running = False
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        self._flush_sync()
        logger.info(f"RL Data Logging stopped. Total entries: {self._entries_flushed}")

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Process the response and log RL data in customer template format.

        Args:
            ctx: The shared proxy context with metadata.
            data: The LLM response object.

        Returns:
            The data unchanged (passes through to next strategy).
        """
        # Get original request from context metadata (set by RequestBufferStrategy)
        request_kwargs = ctx.metadata.get("original_request") or {}

        messages = self._extract_messages_from_kwargs(request_kwargs)
        tools = self._extract_tools_from_kwargs(request_kwargs)
        tool_choice = request_kwargs.get("tool_choice", "auto")
        if isinstance(tool_choice, dict):
            tool_choice = tool_choice.get("type", "auto")

        response_content = self._extract_response_content(data)

        if response_content:
            messages.append({"role": "assistant", "content": response_content})

        token_count = self._extract_token_count(data)

        entry = RLDataEntry(
            uuid=str(uuid_lib.uuid4()),
            messages=messages,
            tools=tools,
            tool_choice=tool_choice if isinstance(tool_choice, str) else "auto",
            token_count=token_count,
            is_valid=True,
            question_category=request_kwargs.get("question_category"),
            complexity_level=request_kwargs.get("complexity_level"),
            question=request_kwargs.get("question"),
            agent_prompt=request_kwargs.get("agent_prompt"),
            relevance_judge=request_kwargs.get("relevance_judge"),
            external_repo_judge=request_kwargs.get("external_repo_judge"),
        )

        self._log_entry(entry)

        return data

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        return self.process(ctx, data)

    def add_feedback(
        self,
        request_id: str,
        feedback_type: str,
        feedback_value: Any,
        feedback_source: str = "user",
    ) -> None:
        feedback_entry = {
            "id": f"feedback_{uuid_lib.uuid4().hex[:12]}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "feedback_type": feedback_type,
            "feedback_value": feedback_value,
            "feedback_source": feedback_source,
        }

        feedback_file = self.log_dir / "feedback.jsonl"
        try:
            with open(feedback_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(feedback_entry) + "\n")
            logger.debug(f"Logged feedback for request {request_id}")
        except Exception as e:
            logger.error(f"Failed to log feedback: {e}")

    def get_stats(self) -> dict[str, Any]:
        return {
            "entries_logged": self._entries_logged,
            "entries_flushed": self._entries_flushed,
            "buffer_size": len(self._buffer),
            "log_dir": str(self.log_dir),
            "format": self.format.value,
            "log_file": str(self._get_log_file()),
        }

    def flush(self) -> None:
        self._flush_sync()
