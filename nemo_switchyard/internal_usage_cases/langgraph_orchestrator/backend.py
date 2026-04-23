"""LangGraph-based orchestrator ``LLMBackend`` — V2 foundation implementation.

The V2 counterpart of the (removed) V1
``NemoSwitchyardLangGraphOrchestratorStrategy``.  Semantics are
unchanged — LangGraph graph with four topologies, lazy MCP connect,
interrupt/resume for client-tool passthrough, per-model token stats —
but the entry point now fits the V2 chain shape::

    [RequestProcessor*] → LangGraphOrchestratorLLMBackend → [ResponseProcessor*] → ResponseTranslator

Request-format translation (Anthropic / Responses → OpenAI Chat) is
delegated to :class:`ChatRequestTranslationEngine`, mirroring
:class:`OpenAILLMBackend`.  Non-OpenAI inbound formats therefore flow
through transparently.

Graph topology (executor loop)::

    START → executor ─┬─→ END               (no tool_calls, or iter ≥ max)
                      │
                      └─→ tool_handler ─→ executor   (loop)
                                │
                                ├─ internal tool_calls → invoke inline
                                └─ external tool_calls → interrupt()

The arrow out of ``executor`` is a LangGraph conditional edge whose
routing function (``route_after_executor``) is a pure-Python predicate,
not an LLM node.  From the client's perspective, Switchyard looks like
a regular LLM endpoint that sometimes returns ``tool_calls``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any

from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)

from nemo_switchyard.foundation.chat_request.base import ChatRequest, ChatRequestType
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_response.base import ChatResponse
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.translation.request_engine import (
    ChatRequestTranslationEngine,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
    LangGraphOrchestratorBackendConfig,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
    GraphBuilder,
    build_checkpointer,
    connect_mcp,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.stats import (
    LangGraphOrchestratorStats,
    StatsCallbackHandler,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

logger = logging.getLogger(__name__)


class LangGraphOrchestratorLLMBackend(LLMBackend):
    """V2 ``LLMBackend`` backed by a LangGraph orchestrator graph.

    Supports ``interrupt()`` / ``Command(resume=...)`` for client-tool
    passthrough at any graph depth (unlike the nested ``Runner.run()``
    pattern of the deprecated Agents SDK orchestrator).  From the
    client's perspective, Switchyard looks like a regular Chat
    Completions endpoint that sometimes returns ``tool_calls``.

    Construction is synchronous; MCP servers are connected lazily on
    the first request (or via :meth:`connect_mcp` at server startup).
    """

    def __init__(
        self,
        config: LangGraphOrchestratorBackendConfig,
    ) -> None:
        self._config = config
        self._stats = LangGraphOrchestratorStats()
        self._stats_lock = threading.Lock()
        self._stats_handler = StatsCallbackHandler(self._stats, self._stats_lock)

        self._mcp_client: Any = None
        self._internal_tools: list[Any] = []
        self._internal_tool_names: set[str] = set()
        self._mcp_connected = False

        self._checkpointer = build_checkpointer(config)
        self._graph: Any = None
        self._graph_built = False

        node_names = [n.name for n in config.nodes]
        logger.info(
            "LangGraph orchestrator backend created: nodes=%s, "
            "mcp_servers=%d, max_iterations=%d",
            node_names,
            len(config.mcp_servers),
            config.max_iterations,
        )

    # ------------------------------------------------------------------
    # V2 LLMBackend interface
    # ------------------------------------------------------------------

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        """Graph speaks OpenAI Chat Completions natively."""
        return [ChatRequestType.OPENAI_CHAT]

    async def call(self, ctx: "ProxyContext", request: ChatRequest) -> ChatResponse:
        """Run the graph for a single request and return a typed response.

        Non-streaming requests return a :class:`CompletionChatResponse`
        wrapping the OpenAI SDK ``ChatCompletion``.  Streaming requests
        return a :class:`StreamingChatResponse` wrapping a
        :class:`ResponseStream` over ``ChatCompletionChunk`` objects —
        the same composable stream primitive used by
        :class:`OpenAILLMBackend` so V2 response processors can tap /
        map the stream uniformly.
        """
        normalized = ChatRequestTranslationEngine.to_any_of(
            request, self.supported_request_types,
        )
        assert isinstance(normalized, OpenAIChatRequest)  # noqa: S101
        data: dict[str, Any] = dict(normalized.body)

        if not self._mcp_connected and self._config.mcp_servers:
            await self.connect_mcp()

        graph = self._ensure_graph()

        if data.get("stream"):
            return StreamingChatResponse(
                ResponseStream(self._astream(ctx, data, graph)),
            )

        completion = await self._call_non_streaming(ctx, data, graph)
        return CompletionChatResponse(completion)

    # ------------------------------------------------------------------
    # Graph lifecycle
    # ------------------------------------------------------------------

    def _ensure_graph(self) -> Any:
        """Lazily build the graph (without MCP — use connect_mcp for that)."""
        if not self._graph_built:
            self._graph = GraphBuilder.build(
                self._config,
                internal_tools=self._internal_tools,
                checkpointer=self._checkpointer,
            )
            self._graph_built = True
        return self._graph

    async def connect_mcp(self) -> None:
        """Connect MCP servers and rebuild the graph with tools.

        Call this at server startup (lifespan event) for MCP-equipped
        configurations.  If no MCP servers are configured, this is a no-op.
        """
        if self._mcp_connected:
            return
        self._mcp_client, self._internal_tools, self._internal_tool_names = (
            await connect_mcp(self._config)
        )
        self._mcp_connected = True
        self._graph = GraphBuilder.build(
            self._config,
            internal_tools=self._internal_tools,
            checkpointer=self._checkpointer,
        )
        self._graph_built = True
        if self._internal_tools:
            logger.info(
                "MCP tools loaded: %s",
                [t.name for t in self._internal_tools],
            )

    async def disconnect_mcp(self) -> None:
        """Disconnect MCP servers."""
        if self._mcp_client:
            try:
                await self._mcp_client.__aexit__(None, None, None)
            except Exception:
                logger.debug("MCP disconnect error", exc_info=True)
            self._mcp_client = None
        self._mcp_connected = False

    # ------------------------------------------------------------------
    # Thread ID derivation
    # ------------------------------------------------------------------

    @staticmethod
    def _thread_id_from_request(data: dict[str, Any]) -> str:
        """Derive a stable thread ID from the request."""
        messages = data.get("messages", [])
        key_msgs = messages[:3] if len(messages) >= 3 else messages
        key = json.dumps(key_msgs, sort_keys=True, default=str)
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    @staticmethod
    def _is_resume(data: dict[str, Any]) -> bool:
        """Detect if this request is resuming a suspended graph."""
        messages = data.get("messages", [])
        return bool(messages) and messages[-1].get("role") == "tool"

    def _build_graph_config(self, thread_id: str) -> dict[str, Any]:
        """Build the ``RunnableConfig`` for a graph invocation.

        Sets ``recursion_limit`` — the LangGraph framework-level cap on
        super-steps — to a bounded multiple of ``max_iterations`` so the
        **manual** ``iteration`` counter in graph state (which only
        counts LLM-backed node invocations — see
        :func:`graph._make_tool_handler`) is the binding semantic
        budget, while the framework limit remains a defense-in-depth
        backstop.

        We multiply because a single semantic "iteration" can cost up
        to ~3 super-steps in the worst-case topology (e.g. reflexion:
        ``executor → tool_handler → executor → critic``).  ``×4 + 10``
        clears that with margin, so ``max_iterations`` always fires
        first in a healthy graph; if a routing bug creates a cycle
        that never passes through an LLM node, the framework limit
        catches it and raises ``GraphRecursionError``.
        """
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": max(50, self._config.max_iterations * 4 + 10),
        }

    # ------------------------------------------------------------------
    # Response builders
    # ------------------------------------------------------------------

    def _build_completion(
        self,
        content: str,
        model: str,
        usage: CompletionUsage | None = None,
        tool_calls: list[ChatCompletionMessageToolCall] | None = None,
        finish_reason: str = "stop",
    ) -> ChatCompletion:
        """Build a ChatCompletion response object."""
        message = ChatCompletionMessage(
            role="assistant",
            content=content if not tool_calls else None,
            tool_calls=tool_calls or None,
        )
        return ChatCompletion(
            id=f"chatcmpl-lg-{uuid.uuid4().hex[:12]}",
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=[
                Choice(
                    index=0,
                    message=message,
                    finish_reason=finish_reason,
                )
            ],
            usage=usage,
        )

    def _build_tool_calls_response(
        self,
        interrupt_data: dict[str, Any],
        data: dict[str, Any],
    ) -> ChatCompletion:
        """Convert an interrupt payload to a tool_calls ChatCompletion."""
        ext_calls = interrupt_data.get("tool_calls", [])
        model = data.get("model", "unknown")

        tc_objects = []
        for tc in ext_calls:
            args = tc.get("args", {})
            args_str = json.dumps(args) if isinstance(args, dict) else str(args)
            tc_objects.append(ChatCompletionMessageToolCall(
                id=tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                type="function",
                function=Function(
                    name=tc.get("name", "unknown"),
                    arguments=args_str,
                ),
            ))

        return self._build_completion(
            content="",
            model=model,
            tool_calls=tc_objects,
            finish_reason="tool_calls",
        )

    def _extract_usage_from_state(self, state: dict[str, Any]) -> CompletionUsage | None:
        """Extract token usage from the final graph state."""
        total_input = 0
        total_output = 0
        for msg in state.get("messages", []):
            metadata = getattr(msg, "usage_metadata", None)
            if metadata:
                total_input += metadata.get("input_tokens", 0)
                total_output += metadata.get("output_tokens", 0)
        if total_input > 0 or total_output > 0:
            return CompletionUsage(
                prompt_tokens=total_input,
                completion_tokens=total_output,
                total_tokens=total_input + total_output,
            )
        return None

    def _record_usage_from_state(self, state: dict[str, Any], model: str) -> None:
        """Record per-model stats from the graph state messages."""
        for msg in state.get("messages", []):
            metadata = getattr(msg, "usage_metadata", None)
            if metadata:
                msg_model = getattr(msg, "response_metadata", {}).get("model_name", model)
                self._stats_handler.record(msg_model, {
                    "input_tokens": metadata.get("input_tokens", 0),
                    "output_tokens": metadata.get("output_tokens", 0),
                })

    def _result_to_chat_completion(
        self, state: dict[str, Any], data: dict[str, Any],
    ) -> ChatCompletion:
        """Convert final graph state to a ChatCompletion."""
        model = data.get("model", "unknown")
        messages = state.get("messages", [])

        content = ""
        if messages:
            content = getattr(messages[-1], "content", "") or ""

        usage = self._extract_usage_from_state(state)
        self._record_usage_from_state(state, model)
        return self._build_completion(content=content, model=model, usage=usage)

    # ------------------------------------------------------------------
    # Non-streaming execution
    # ------------------------------------------------------------------

    async def _call_non_streaming(
        self, ctx: "ProxyContext", data: dict[str, Any], graph: Any,
    ) -> ChatCompletion:
        """Non-streaming execution path — returns a raw ``ChatCompletion``."""
        from langgraph.types import Command

        model = data.get("model", "unknown")
        thread_id = self._thread_id_from_request(data)
        graph_config = self._build_graph_config(thread_id)

        with self._stats_lock:
            self._stats.record_request()

        if self._is_resume(data):
            tool_results = self._extract_tool_results(data)
            result = await graph.ainvoke(
                Command(resume=tool_results), config=graph_config,
            )
        else:
            state = self._build_initial_state(data)
            result = await graph.ainvoke(state, config=graph_config)

        snapshot = await graph.aget_state(graph_config)
        if snapshot.next:
            tasks = getattr(snapshot, "tasks", [])
            if tasks:
                interrupts = getattr(tasks[0], "interrupts", [])
                if interrupts:
                    interrupt_data = interrupts[0].value
                    ctx.metadata["_proxy_actual_model"] = model
                    return self._build_tool_calls_response(interrupt_data, data)

        ctx.metadata["_proxy_actual_model"] = model
        return self._result_to_chat_completion(result, data)

    # ------------------------------------------------------------------
    # Streaming execution
    # ------------------------------------------------------------------

    async def _astream(
        self, ctx: "ProxyContext", data: dict[str, Any], graph: Any,
    ) -> "AsyncIterator[ChatCompletionChunk]":
        """Streaming execution path — yields ChatCompletionChunk objects.

        Consumed by :class:`ResponseStream` via ``StreamingChatResponse``.
        """
        from langgraph.types import Command

        model = data.get("model", "unknown")
        thread_id = self._thread_id_from_request(data)
        graph_config = self._build_graph_config(thread_id)
        stream_id = f"chatcmpl-lg-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        with self._stats_lock:
            self._stats.record_request()

        if self._is_resume(data):
            tool_results = self._extract_tool_results(data)
            input_val: Any = Command(resume=tool_results)
        else:
            input_val = self._build_initial_state(data)

        total_input_tokens = 0
        total_output_tokens = 0

        async for event in graph.astream_events(
            input_val, config=graph_config, version="v2",
        ):
            if event["event"] == "on_chat_model_stream":
                chunk_msg = event["data"].get("chunk")
                if chunk_msg:
                    content = getattr(chunk_msg, "content", None)
                    if content:
                        yield ChatCompletionChunk(
                            id=stream_id,
                            object="chat.completion.chunk",
                            created=created,
                            model=model,
                            choices=[ChunkChoice(
                                index=0,
                                delta=ChoiceDelta(content=content, role="assistant"),
                                finish_reason=None,
                            )],
                        )
            elif event["event"] == "on_chat_model_end":
                output = event["data"].get("output")
                if output:
                    metadata = getattr(output, "usage_metadata", None)
                    if metadata:
                        total_input_tokens += metadata.get("input_tokens", 0)
                        total_output_tokens += metadata.get("output_tokens", 0)
                        msg_model = getattr(
                            output, "response_metadata", {},
                        ).get("model_name", model)
                        self._stats_handler.record(msg_model, {
                            "input_tokens": metadata.get("input_tokens", 0),
                            "output_tokens": metadata.get("output_tokens", 0),
                        })

        # Check for interrupt after stream ends
        snapshot = await graph.aget_state(graph_config)
        if snapshot.next:
            tasks = getattr(snapshot, "tasks", [])
            if tasks:
                interrupts = getattr(tasks[0], "interrupts", [])
                if interrupts:
                    interrupt_data = interrupts[0].value
                    ext_calls = interrupt_data.get("tool_calls", [])
                    for tc in ext_calls:
                        args = tc.get("args", {})
                        args_str = json.dumps(args) if isinstance(args, dict) else str(args)
                        yield ChatCompletionChunk(
                            id=stream_id,
                            object="chat.completion.chunk",
                            created=created,
                            model=model,
                            choices=[ChunkChoice(
                                index=0,
                                delta=ChoiceDelta(tool_calls=[{
                                    "index": 0,
                                    "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                                    "type": "function",
                                    "function": {
                                        "name": tc.get("name", ""),
                                        "arguments": args_str,
                                    },
                                }]),
                                finish_reason=None,
                            )],
                        )
                    yield ChatCompletionChunk(
                        id=stream_id,
                        object="chat.completion.chunk",
                        created=created,
                        model=model,
                        choices=[ChunkChoice(
                            index=0,
                            delta=ChoiceDelta(content=None),
                            finish_reason="tool_calls",
                        )],
                    )
                    ctx.metadata["_proxy_actual_model"] = model
                    return

        usage = None
        if total_input_tokens > 0 or total_output_tokens > 0:
            usage = CompletionUsage(
                prompt_tokens=total_input_tokens,
                completion_tokens=total_output_tokens,
                total_tokens=total_input_tokens + total_output_tokens,
            )

        ctx.metadata["_proxy_actual_model"] = model
        yield ChatCompletionChunk(
            id=stream_id,
            object="chat.completion.chunk",
            created=created,
            model=model,
            choices=[ChunkChoice(
                index=0,
                delta=ChoiceDelta(content=None),
                finish_reason="stop",
            )],
            usage=usage,
        )

    # ------------------------------------------------------------------
    # State builders
    # ------------------------------------------------------------------

    def _build_initial_state(self, data: dict[str, Any]) -> dict[str, Any]:
        """Build the initial graph state from a request dict."""
        from langchain_core.messages import convert_to_messages
        lc_messages = convert_to_messages(data.get("messages", []))
        return {
            "messages": lc_messages,
            "client_tools": data.get("tools", []),
            "internal_tool_names": self._internal_tool_names,
            "iteration": 0,
        }

    def _extract_tool_results(self, data: dict[str, Any]) -> list[Any]:
        """Extract tool results from a resume request for Command(resume=...)."""
        from langchain_core.messages import ToolMessage

        messages = data.get("messages", [])
        tool_messages: list[Any] = []
        for msg in reversed(messages):
            if msg.get("role") != "tool":
                break
            tool_messages.append(ToolMessage(
                content=msg.get("content", ""),
                tool_call_id=msg.get("tool_call_id", ""),
            ))
        tool_messages.reverse()
        return tool_messages

    # ------------------------------------------------------------------
    # Stats API (RoutingStatsProvider protocol)
    # ------------------------------------------------------------------

    def get_routing_stats(self) -> dict[str, Any]:
        """Return a snapshot of per-model token and request stats."""
        with self._stats_lock:
            return self._stats.to_dict()

    def reset_routing_stats(self) -> None:
        """Reset all stats counters to zero."""
        with self._stats_lock:
            self._stats.reset()
        logger.info("LangGraph orchestrator stats reset")

    def get_endpoint(self) -> "NemoSwitchyardEndpoint | None":
        """Contribute the ``/v1/routing/stats`` endpoint.

        Picked up by ``NemoSwitchyardServer`` during V2 app setup —
        :meth:`SwitchyardV2.iter_components` yields this backend, and
        the server calls ``component.get_endpoint()`` on every
        component that defines it.
        """
        from nemo_switchyard.server.endpoints.routing_stats_endpoint import (
            RoutingStatsEndpoint,
        )
        return RoutingStatsEndpoint(self)
