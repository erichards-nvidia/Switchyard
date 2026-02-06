"""Mock LLM strategy for performance testing without API overhead."""

from typing import Any, AsyncIterator

from nemo_switchyard.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy


class MockLLMStrategy(NemoSwitchyardStrategy):
    """Mock LLM backend for performance testing.

    This strategy eliminates real API latency by returning mock responses
    that match OpenAI format. It supports both streaming and non-streaming modes.

    Attributes:
        response_tokens: Number of tokens in mock response
        chunk_count: Number of chunks to emit in streaming mode
        tool_call: Whether to include tool calls in response
    """

    def __init__(
        self,
        response_tokens: int = 100,
        chunk_count: int = 10,
        tool_call: bool = False,
    ):
        """Initialize mock LLM strategy.

        Args:
            response_tokens: Approximate token count in response
            chunk_count: Number of streaming chunks to emit
            tool_call: Whether to include tool calls in response
        """
        self.response_tokens = response_tokens
        self.chunk_count = chunk_count
        self.tool_call = tool_call

    def process(self, ctx: ProxyContext, data: Any) -> Any:
        """Return mock non-streaming response.

        Args:
            ctx: Proxy context
            data: Request data (kwargs dict)

        Returns:
            Mock OpenAI-format response
        """
        # Check if streaming is requested
        if isinstance(data, dict) and data.get("stream"):
            # For sync, we can't return a generator, so just return non-streaming
            return self._create_response(data)

        return self._create_response(data)

    async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
        """Return mock response (streaming or non-streaming).

        Args:
            ctx: Proxy context
            data: Request data (kwargs dict)

        Returns:
            Mock response or async generator for streaming
        """
        # Check if streaming is requested
        if isinstance(data, dict) and data.get("stream"):
            return self._create_streaming_response(data)

        return self._create_response(data)

    def _create_response(self, data: dict) -> dict:
        """Create a mock non-streaming response.

        Args:
            data: Request data

        Returns:
            Mock OpenAI-format response
        """
        # Generate mock content
        content = self._generate_content()

        response = {
            "id": "mock-completion-id",
            "object": "chat.completion",
            "created": 1234567890,
            "model": data.get("model", "gpt-4o"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": self.response_tokens,
                "total_tokens": 50 + self.response_tokens,
            },
        }

        # Add tool calls if requested
        if self.tool_call:
            response["choices"][0]["message"]["tool_calls"] = [
                {
                    "id": "call_mock123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "San Francisco", "unit": "celsius"}',
                    },
                }
            ]

        return response

    async def _create_streaming_response(self, data: dict) -> AsyncIterator[dict]:
        """Create a mock streaming response.

        Args:
            data: Request data

        Yields:
            Mock streaming chunks in OpenAI format
        """
        model = data.get("model", "gpt-4o")
        content_per_chunk = self.response_tokens // self.chunk_count

        # Initial chunk
        yield {
            "id": "mock-completion-id",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }

        # Content chunks
        for i in range(self.chunk_count):
            chunk_content = f"chunk{i} " * content_per_chunk
            yield {
                "id": "mock-completion-id",
                "object": "chat.completion.chunk",
                "created": 1234567890,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": chunk_content},
                        "finish_reason": None,
                    }
                ],
            }

        # Final chunk
        yield {
            "id": "mock-completion-id",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }

    def _generate_content(self) -> str:
        """Generate mock content of approximately the right token count.

        Returns:
            Mock response text
        """
        # Rough approximation: 1 token ≈ 4 characters
        # Generate words that are about 5 characters each
        words_needed = (self.response_tokens * 4) // 5
        return " ".join([f"word{i}" for i in range(words_needed)])
