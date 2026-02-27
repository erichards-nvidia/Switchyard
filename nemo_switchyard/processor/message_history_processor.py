"""Message history processor for logging in the original format."""

import uuid as uuid_lib
from typing import Any

from nemo_switchyard.processor.log_entry_processor import LogEntryProcessor, ProcessorInput


class MessageHistoryProcessor(LogEntryProcessor):
    """
    Processor that logs conversation history in the original format.

    Produces entries with:
    - uuid: Unique identifier for the log entry
    - messages: Full conversation history including assistant response
    - tools: Tool definitions from the request
    - tool_choice: Tool choice setting from the request
    - token_count: Token usage statistics
    - is_valid: Always True for successful responses
    """

    def __init__(
        self,
        include_system_prompt: bool = True,
        include_tool_calls: bool = True,
        max_content_length: int | None = None,
    ) -> None:
        """
        Initialize the message history processor.

        Args:
            include_system_prompt: Whether to include system prompts in logs.
            include_tool_calls: Whether to include tool calls in logs.
            max_content_length: Max content length before truncation (None = unlimited).
        """
        self.include_system_prompt = include_system_prompt
        self.include_tool_calls = include_tool_calls
        self.max_content_length = max_content_length

    def _truncate_content(self, content: str) -> str:
        """Truncate content if it exceeds the configured limit."""
        if self.max_content_length and len(content) > self.max_content_length:
            return content[: self.max_content_length] + "...[truncated]"
        return content

    def _extract_messages_from_request(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract messages from the original request."""
        messages = []
        raw_messages = request.get("messages", [])
        enhanced = request.get("_proxy_defer_tool_results", False)

        for msg in raw_messages:
            role = msg.get("role", "")

            if role == "system" and not self.include_system_prompt:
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
                if enhanced:
                    msg_dict["function_names"] = [
                        tc.get("function", {}).get("name", "")
                        for tc in msg["tool_calls"]
                        if tc.get("function", {}).get("name")
                    ]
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

    def process(self, input_data: ProcessorInput) -> dict[str, Any]:
        """
        Process input into message history format.

        Args:
            input_data: The processor input.

        Returns:
            Log entry dict with uuid, messages, tools, tool_choice, token_count, is_valid.
        """
        request = input_data.original_request

        # Build messages list
        messages = self._extract_messages_from_request(request)

        # Add assistant response
        assistant_msg: dict[str, Any] = {"role": "assistant"}
        if input_data.accumulated_content:
            assistant_msg["content"] = self._truncate_content(input_data.accumulated_content)
        if input_data.tool_calls and self.include_tool_calls:
            assistant_msg["tool_calls"] = input_data.tool_calls
            if request.get("_proxy_defer_tool_results", False):
                assistant_msg["function_names"] = [
                    tc.get("function", {}).get("name", "")
                    for tc in input_data.tool_calls
                    if tc.get("function", {}).get("name")
                ]
        messages.append(assistant_msg)

        # Extract tools
        tools = self._extract_tools_from_request(request)

        # Get tool choice
        tool_choice = request.get("tool_choice", "auto")
        if isinstance(tool_choice, dict):
            tool_choice = tool_choice.get("type", "auto")

        # Build entry with token usage
        entry = {
            "uuid": str(uuid_lib.uuid4()),
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice if isinstance(tool_choice, str) else "auto",
            "token_count": {
                "prompt_tokens": input_data.usage.get("prompt_tokens", 0),
                "completion_tokens": input_data.usage.get("completion_tokens", 0),
                "total_tokens": input_data.usage.get("total_tokens", 0),
            },
            "is_valid": True,
        }

        return entry
