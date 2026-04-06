"""Pair processor for logging in OpenCode trace format."""

import json
import os
import platform
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from nemo_switchyard.log_format.log_entry import LogFormatter, LogFormatterInput


class PairFormatter(LogFormatter):
    """
    Processor that logs request-response pairs in OpenAI format.

    Follows the OpenCode trace-logger pattern with full request/response objects.
    Uses two-phase approach: create_trace_entry() then update_trace_with_response().

    Produces entries with:
    - timestamp: ISO timestamp
    - sessionID: Session identifier
    - requestID: Unique request identifier
    - providerID: Provider identifier (e.g., "openai")
    - modelID: Model identifier
    - agent: Agent name
    - duration: Request duration in milliseconds
    - request: Full request object
    - response: Full response object in OpenAI format
    - error: Error information if any
    - system: System information
    """

    def __init__(
        self,
        provider_id: str = "openai",
        agent: str = "assistant",
        include_system_info: bool = True,
        max_content_length: int | None = None,
    ) -> None:
        """
        Initialize the pair processor.

        Args:
            provider_id: Provider identifier (e.g., "openai", "anthropic").
            agent: Agent name for the trace entry.
            include_system_info: Whether to include system information in traces.
            max_content_length: Max content length before truncation (None = unlimited).

        Note:
            Session ID is extracted dynamically from each request via the
            `_proxy_session_id` field (set from the proxy_x_session_id header).
            If not provided in the request, a new UUID is generated per request.
        """
        self.provider_id = provider_id
        self.agent = agent
        self.include_system_info = include_system_info
        self.max_content_length = max_content_length

    def _generate_request_id(self) -> str:
        """Generate unique request ID like trace_m1234_xyz789."""
        timestamp = hex(int(time.time() * 1000))[2:]
        random_part = uuid.uuid4().hex[:8]
        return f"trace_{timestamp}_{random_part}"

    def _parse_model_string(self, model: str) -> tuple[str | None, str]:
        """
        Parse a model string in format {provider/model_name} into provider and model.

        Splits on the last '/' to extract provider and model name.
        Example: "nvidia/openai/gpt-oss-20b" -> ("nvidia/openai", "gpt-oss-20b")

        Args:
            model: The model string to parse.

        Returns:
            Tuple of (provider, model_name). Provider is None if no '/' in string.
        """
        if not model or "/" not in model:
            return None, model

        last_slash_idx = model.rfind("/")
        provider = model[:last_slash_idx]
        model_name = model[last_slash_idx + 1:]
        return provider, model_name

    def _format_tools(
        self, tools: list[dict[str, Any]] | dict[str, Any] | None,
    ) -> list[dict[str, Any]] | None:
        """
        Convert tools dict to array if needed.

        Handles dict format like {bash: {name: "bash"}} converting to [{name: "bash"}].

        Args:
            tools: Tools in list or dict format, or None.

        Returns:
            Tools as a list, or None if empty/None.
        """
        if tools is None:
            return None
        if isinstance(tools, dict):
            tools_array = list(tools.values())
            return tools_array if tools_array else None
        if isinstance(tools, list):
            return tools if tools else None
        return None

    def _format_tool_calls(self, tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Format tool calls to OpenAI format.

        Args:
            tool_calls: List of tool calls in various formats.

        Returns:
            Tool calls formatted in OpenAI format.
        """
        formatted = []
        for tc in tool_calls:
            # Handle both formats: {name, input} and {function: {name, arguments}}
            func_data = tc.get("function", {})
            name = tc.get("name", func_data.get("name", ""))

            # Get arguments - could be in "input" or "function.arguments"
            arguments = tc.get("input", func_data.get("arguments", {}))
            if isinstance(arguments, dict):
                arguments = json.dumps(arguments)
            elif not isinstance(arguments, str):
                arguments = str(arguments)

            formatted.append({
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": arguments,
                },
            })
        return formatted

    def _truncate_content(self, content: str) -> str:
        """Truncate content if it exceeds the configured limit."""
        if self.max_content_length and len(content) > self.max_content_length:
            return content[: self.max_content_length] + "...[truncated]"
        return content

    def _get_system_info(self) -> dict[str, Any]:
        """Get system information."""
        return {
            "hostname": os.environ.get("HOSTNAME"),
            "platform": platform.system().lower(),
            "release": platform.release(),
            "python_version": platform.python_version(),
        }

    def create_trace_entry(self, original_request: dict[str, Any]) -> dict[str, Any]:
        """
        Create initial trace entry with request data.

        Called BEFORE the LLM call. Response will be added later.

        Args:
            original_request: The original request dictionary.
                May contain `_proxy_session_id` field set from the proxy_x_session_id header.

        Returns:
            Trace entry dict with request data populated, response fields as None.
        """
        model = original_request.get("model", "")
        messages = original_request.get("messages", [])
        tools = original_request.get("tools")

        # Get session_id from request header, or generate a new UUID
        session_id = original_request.get("_proxy_session_id") or str(uuid.uuid4())

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sessionID": session_id,
            "requestID": self._generate_request_id(),
            "providerID": self.provider_id,
            "modelID": model,
            "agent": self.agent,
            "duration": None,  # Set when response received
            "request": {
                "model": model,
                "messages": messages,  # Already includes system messages
                "temperature": original_request.get("temperature"),
                "top_p": original_request.get("top_p"),
                "stream": original_request.get("stream", True),
                "stream_options": original_request.get("stream_options", {"include_usage": True}),
                "tools": self._format_tools(tools),
                "max_tokens": original_request.get("max_tokens"),
            },
            "response": None,  # Set when response received
            "error": None,
            "system": None,
        }

    def update_trace_with_response(
        self,
        entry: dict[str, Any],
        accumulated_content: str,
        tool_calls: list[dict[str, Any]],
        usage: dict[str, int],
        duration: int | None = None,
        error: Exception | None = None,
        reasoning_content: str | None = None,
    ) -> None:
        """
        Update trace entry with response data.

        Called AFTER the LLM call completes (or errors).
        Modifies entry in place.

        Args:
            entry: The trace entry dict to update.
            accumulated_content: The accumulated response content.
            tool_calls: List of tool calls from the response.
            usage: Token usage statistics.
            duration: Request duration in milliseconds.
            error: Exception if the request failed.
            reasoning_content: The reasoning content from models that support it (e.g., o1).
        """
        if duration is not None:
            entry["duration"] = duration

        # Handle error case
        if error is not None:
            entry["error"] = {
                "name": type(error).__name__,
                "message": str(error),
                "stack": getattr(error, "__traceback__", None),
            }
            if self.include_system_info:
                entry["system"] = self._get_system_info()
            return

        # Build response object
        model = entry["request"]["model"]
        message_content = self._truncate_content(accumulated_content) if accumulated_content else None
        formatted_tool_calls = self._format_tool_calls(tool_calls) if tool_calls else None

        entry["response"] = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": message_content,
                    "tool_calls": formatted_tool_calls,
                    "reasoning_content": reasoning_content,
                    "refusal": None,
                },
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "logprobs": None,
            }],
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
                "cache_read_tokens": usage.get("cache_read_tokens", 0),
                "cache_write_tokens": usage.get("cache_write_tokens", 0),
            },
        }

        if self.include_system_info:
            entry["system"] = self._get_system_info()

    def process(self, input_data: LogFormatterInput) -> dict[str, Any]:
        """
        Process input into OpenCode trace format.

        Combines create_trace_entry + update_trace_with_response into single call.
        For streaming, the strategy can call these separately if timing is needed.

        Args:
            input_data: The processor input.

        Returns:
            Complete trace entry dict in OpenCode format.
        """
        entry = self.create_trace_entry(input_data.original_request)

        # Use the actual model from context metadata if available (set by OpenAI client strategy)
        # This captures the model after any proxy override, not the original request model
        actual_model = input_data.ctx.metadata.get("_proxy_actual_model")
        if actual_model:
            # Parse model string format: {provider/model_name} -> providerID, modelID
            # Example: "nvidia/openai/gpt-oss-20b" -> providerID="nvidia/openai", modelID="gpt-oss-20b"
            parsed_provider, parsed_model = self._parse_model_string(actual_model)
            entry["modelID"] = parsed_model
            if parsed_provider:
                entry["providerID"] = parsed_provider

        self.update_trace_with_response(
            entry,
            input_data.accumulated_content,
            input_data.tool_calls,
            input_data.usage,
            reasoning_content=input_data.reasoning_content,
        )
        return entry
