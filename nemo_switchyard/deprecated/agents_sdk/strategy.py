"""Orchestrator strategy using the OpenAI Agents SDK.

Input messages flow through the SDK with near-zero conversion:

* **user / assistant (text)** — pass directly as ``EasyInputMessageParam``.
  The SDK's ``TResponseInputItem`` union already accepts Chat Completions
  style ``{"role": …, "content": …}`` dicts.
* **system / developer** — extracted and merged into the orchestrator's
  ``dynamic_instructions`` so they combine with the base system prompt.
* **assistant with tool_calls** — restructured to Responses API
  ``function_call`` items (field rename only).
* **tool results** — restructured to ``function_call_output`` items.

Output is reconstructed as a ``ChatCompletion`` from ``RunResult``, using
the SDK-provided ``last_response_id`` and aggregated usage.
"""

import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agents import (
    Agent,
    ModelSettings,
    OpenAIChatCompletionsModel,
    Runner,
    set_default_openai_api,
    set_tracing_disabled,
)
from agents.models.interface import Model
from openai import AsyncOpenAI
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta

from nemo_switchyard.deprecated.agents_sdk.config import (
    NemoSwitchyardAgentsSdkOrchestratorStrategyConfig,
)
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

logger = logging.getLogger(__name__)

_DEFAULT_INSTRUCTIONS = (
    "You are an expert software engineer and systems administrator. "
    "Follow the user's instructions precisely, including any response format "
    "requirements (JSON schemas, structured output, etc.). "
    "Think step by step. Be concise and actionable."
)

_DELEGATION_GUIDANCE = (
    "\n\nYou have access to specialist LLMs as tools, each with different "
    "capability levels. Choose the right specialist for the job:\n"
    "- Delegate complex tasks: multi-step debugging, architectural decisions, "
    "intricate algorithms, hard system administration, or tasks requiring "
    "deep reasoning.\n"
    "- Delegate simple tasks: straightforward file operations, routine shell "
    "commands, simple lookups, boilerplate code generation, or quick factual "
    "answers.\n"
    "- Answer directly only for trivial follow-ups or when no specialist "
    "would add value.\n\n"
    "CRITICAL — the specialist can ONLY see the text you pass in the tool "
    "call. It has NO access to the conversation history, system prompt, or "
    "any prior messages. You MUST include in your tool call:\n"
    "1. The complete task description.\n"
    "2. ALL response format requirements VERBATIM (JSON schemas, field "
    "names, structural constraints). Do NOT summarize — copy them exactly.\n"
    "3. Any relevant context from prior messages the specialist needs."
)

_DEFAULT_SPECIALIST_INSTRUCTIONS = (
    "You are an expert software engineer and systems administrator handling "
    "a delegated subtask. Provide a precise, complete answer. "
    "If the task includes a required response format (JSON schema, structured "
    "output, etc.), you MUST follow it exactly. Do not add commentary outside "
    "the requested format."
)


def _sanitize_tool_name(model_id: str) -> str:
    """Convert a model ID to a valid function-style tool name."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", model_id)


# ---------------------------------------------------------------------------
# Stats-tracking model wrapper
# ---------------------------------------------------------------------------


class _StatsTrackingModel(Model):
    """Thin wrapper that delegates to an inner ``Model`` and records per-call
    token usage into an ``OrchestratorStats`` bucket under *model_id*.

    This replaces the fragile even/odd index heuristic: each model (orchestrator
    and every specialist) gets its own wrapper, so attribution is always correct.

    Set ``SWITCHYARD_TRACE_DIR`` to a directory path to dump full request/response
    JSON traces for each model call.
    """

    _call_counter: int = 0
    _counter_lock = threading.Lock()

    def __init__(
        self,
        inner: Model,
        model_id: str,
        stats: "OrchestratorStats",
        stats_lock: threading.Lock,
    ) -> None:
        self._inner = inner
        self._model_id = model_id
        self._stats = stats
        self._stats_lock = stats_lock
        self._trace_dir = os.environ.get("SWITCHYARD_TRACE_DIR")

    # --- forwarded Model interface ---

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        if self._trace_dir:
            self._dump_request(args, kwargs)
        response = await self._inner.get_response(*args, **kwargs)
        self._record(response)
        if self._trace_dir:
            self._dump_response(response)
        return response

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        async for event in self._inner.stream_response(*args, **kwargs):
            yield event
        # Stream responses don't carry per-call usage in the same way;
        # stats for streamed runs are recorded from RunResult in _record_stats.

    def get_retry_advice(self, request: Any) -> Any:
        return self._inner.get_retry_advice(request)

    async def close(self) -> None:
        await self._inner.close()

    # --- stats recording ---

    def _record(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if not usage:
            return
        prompt = getattr(usage, "input_tokens", 0) or 0
        completion = getattr(usage, "output_tokens", 0) or 0
        reasoning = 0
        output_details = getattr(usage, "output_tokens_details", None)
        if output_details:
            reasoning = getattr(output_details, "reasoning_tokens", 0) or 0
        cached = 0
        input_details = getattr(usage, "input_tokens_details", None)
        if input_details:
            cached = getattr(input_details, "cached_tokens", 0) or 0
        with self._stats_lock:
            self._stats.record_usage(
                self._model_id, prompt, completion, reasoning, cached,
            )

    # --- trace dumping ---

    def _next_seq(self) -> int:
        with _StatsTrackingModel._counter_lock:
            _StatsTrackingModel._call_counter += 1
            return _StatsTrackingModel._call_counter

    def _dump_request(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        try:
            seq = self._next_seq()
            trace_dir = self._trace_dir
            if not trace_dir:
                return
            os.makedirs(trace_dir, exist_ok=True)

            # get_response(system_instructions, input, model_settings, tools, ...)
            system_instructions = args[0] if len(args) > 0 else kwargs.get("system_instructions")
            input_items = args[1] if len(args) > 1 else kwargs.get("input")
            tools = args[3] if len(args) > 3 else kwargs.get("tools")

            def _serialize(obj: Any) -> Any:
                if obj is None:
                    return None
                if isinstance(obj, str):
                    return obj
                if isinstance(obj, list):
                    return [_serialize(i) for i in obj]
                if isinstance(obj, dict):
                    return obj
                if hasattr(obj, "model_dump"):
                    return obj.model_dump()
                if hasattr(obj, "__dict__"):
                    return {k: str(v) for k, v in obj.__dict__.items()
                            if not k.startswith("_")}
                return str(obj)

            tool_defs = None
            if tools:
                tool_defs = []
                for t in tools:
                    td: dict[str, Any] = {"name": getattr(t, "name", str(t))}
                    if hasattr(t, "description"):
                        td["description"] = t.description
                    if hasattr(t, "params_json_schema"):
                        td["params_schema"] = t.params_json_schema
                    tool_defs.append(td)

            trace = {
                "seq": seq,
                "model_id": self._model_id,
                "type": "request",
                "system_instructions": system_instructions,
                "input": _serialize(input_items),
                "tools": tool_defs,
            }
            path = os.path.join(trace_dir, f"{seq:04d}_req_{_sanitize_tool_name(self._model_id)}.json")
            with open(path, "w") as f:
                json.dump(trace, f, indent=2, default=str)
        except Exception:
            logger.debug("Failed to dump request trace", exc_info=True)

    def _dump_response(self, response: Any) -> None:
        try:
            trace_dir = self._trace_dir
            if not trace_dir:
                return
            seq = _StatsTrackingModel._call_counter  # use current (already incremented)

            output_items = []
            if hasattr(response, "output"):
                for item in response.output:
                    if hasattr(item, "model_dump"):
                        output_items.append(item.model_dump())
                    else:
                        output_items.append(str(item))

            usage_dict = None
            if hasattr(response, "usage") and response.usage:
                u = response.usage
                usage_dict = {
                    "input_tokens": getattr(u, "input_tokens", 0),
                    "output_tokens": getattr(u, "output_tokens", 0),
                }

            trace = {
                "seq": seq,
                "model_id": self._model_id,
                "type": "response",
                "output": output_items,
                "usage": usage_dict,
            }
            path = os.path.join(trace_dir, f"{seq:04d}_resp_{_sanitize_tool_name(self._model_id)}.json")
            with open(path, "w") as f:
                json.dump(trace, f, indent=2, default=str)
        except Exception:
            logger.debug("Failed to dump response trace", exc_info=True)


# ---------------------------------------------------------------------------
# Stats tracking
# ---------------------------------------------------------------------------


@dataclass
class _ModelStats:
    """Accumulated token stats for a single model."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class OrchestratorStats:
    """Per-model token and request stats for the orchestrator strategy.

    Each model (orchestrator + specialists) gets its own bucket.
    Thread-safe via an external lock held by the strategy.
    """

    models: dict[str, _ModelStats] = field(default_factory=dict)
    total_requests: int = 0

    def record_request(self) -> None:
        self.total_requests += 1

    def record_usage(
        self, model: str, prompt: int, completion: int,
        reasoning: int = 0, cached: int = 0,
    ) -> None:
        if model not in self.models:
            self.models[model] = _ModelStats()
        bucket = self.models[model]
        bucket.calls += 1
        bucket.prompt_tokens += prompt
        bucket.completion_tokens += completion
        bucket.total_tokens += prompt + completion
        bucket.reasoning_tokens += reasoning
        bucket.cached_tokens += cached

    def to_dict(self) -> dict[str, Any]:
        total_prompt = sum(m.prompt_tokens for m in self.models.values())
        total_completion = sum(m.completion_tokens for m in self.models.values())
        total_tokens = total_prompt + total_completion
        result: dict[str, Any] = {
            "total_requests": self.total_requests,
            "total_tokens": {
                "prompt": total_prompt,
                "completion": total_completion,
                "total": total_tokens,
            },
            "models": {},
        }
        for model, stats in self.models.items():
            pct = (stats.total_tokens / total_tokens * 100) if total_tokens else 0.0
            result["models"][model] = {
                "calls": stats.calls,
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.total_tokens,
                "token_pct": round(pct, 2),
                "reasoning_tokens": stats.reasoning_tokens,
                "cached_tokens": stats.cached_tokens,
            }
        return result

    def reset(self) -> None:
        self.models.clear()
        self.total_requests = 0


class NemoSwitchyardAgentsSdkOrchestratorStrategy(NemoSwitchyardStrategy):
    """Orchestrator strategy backed by the OpenAI Agents SDK.

    Replaces ``NemoSwitchyardOpenAIClientStrategy`` in the strategy chain.
    Instead of a single LLM call, it runs an Agents SDK execution loop that
    can answer directly, invoke tools, or delegate to specialist agents.

    Each ``ModelDescriptor`` in ``config.available_models`` is wrapped as a
    specialist ``Agent`` and exposed via ``Agent.as_tool()``.  The SDK's
    ``Runner`` self-resolves agent-tool calls in a nested execution loop,
    transparent to the client.
    """

    def __init__(self, config: NemoSwitchyardAgentsSdkOrchestratorStrategyConfig) -> None:
        self._config = config

        set_default_openai_api("chat_completions")
        set_tracing_disabled(True)

        self._stats = OrchestratorStats()
        self._stats_lock = threading.Lock()

        client_kwargs: dict[str, Any] = {}
        if config.orchestrator_api_key:
            client_kwargs["api_key"] = config.orchestrator_api_key
        if config.orchestrator_base_url:
            client_kwargs["base_url"] = config.orchestrator_base_url

        client = AsyncOpenAI(**client_kwargs)
        raw_orchestrator_model = OpenAIChatCompletionsModel(
            model=config.orchestrator_model,
            openai_client=client,
        )
        orchestrator_model = _StatsTrackingModel(
            raw_orchestrator_model, config.orchestrator_model,
            self._stats, self._stats_lock,
        )

        # --- Build specialist agent-tools from available_models ---
        tools = []
        for descriptor in config.available_models:
            sdk_model = descriptor.to_sdk_model()
            tracked_model = _StatsTrackingModel(
                sdk_model, descriptor.model_id,
                self._stats, self._stats_lock,
            )
            model_settings = descriptor.to_model_settings()

            specialist_base_instructions = (
                descriptor.instructions
                or config.default_specialist_instructions
                or _DEFAULT_SPECIALIST_INSTRUCTIONS
            )
            specialist = Agent(
                name=descriptor.model_id,
                model=tracked_model,
                model_settings=model_settings,
                instructions=self._make_specialist_instructions(
                    specialist_base_instructions
                ),
            )

            tool_name = descriptor.tool_name or _sanitize_tool_name(descriptor.model_id)
            tool_description = descriptor.description or f"Delegate to {descriptor.model_id}"

            tools.append(specialist.as_tool(
                tool_name=tool_name,
                tool_description=tool_description,
            ))

        self._has_specialists = len(tools) > 0

        orch_settings_kwargs: dict[str, Any] = {
            "parallel_tool_calls": config.parallel_tool_calls,
        }
        if config.orchestrator_reasoning_effort:
            from agents.model_settings import Reasoning
            orch_settings_kwargs["reasoning"] = Reasoning(
                effort=config.orchestrator_reasoning_effort,
            )

        orchestrator_settings = ModelSettings(**orch_settings_kwargs)

        self._agent = Agent(
            name="orchestrator",
            model=orchestrator_model,
            model_settings=orchestrator_settings,
            instructions=self._dynamic_instructions,
            tools=tools,
        )

        specialist_names = [_sanitize_tool_name(d.model_id) for d in config.available_models]
        logger.info(
            "Orchestrator strategy initialized: model=%s, base_url=%s, specialists=%s",
            config.orchestrator_model,
            config.orchestrator_base_url or "<default>",
            specialist_names or "(none)",
        )

    # ------------------------------------------------------------------
    # Instructions
    # ------------------------------------------------------------------

    @staticmethod
    def _make_specialist_instructions(
        base_instructions: str,
    ) -> Callable[[Any, Any], str]:
        """Return a dynamic-instructions callback for a specialist agent.

        The callback appends any system/developer message from the run
        context.  For everything else (task descriptions, format specs,
        terminal observations) the orchestrator is responsible for
        including the relevant context in its tool-call text.
        """

        def _instructions(ctx: Any, _agent: Any) -> str:
            if ctx and hasattr(ctx, "context"):
                raw = ctx.context if isinstance(ctx.context, dict) else None
                if isinstance(raw, dict):
                    system_msg = raw.get("system_message")
                    if system_msg:
                        return (
                            f"{base_instructions}\n\n"
                            f"--- Task context ---\n"
                            f"{system_msg}"
                        )
            return base_instructions

        return _instructions

    def _dynamic_instructions(self, ctx: Any, _agent: Any) -> str:
        """Build orchestrator instructions per-request.

        Prompt precedence: config fields > module-level defaults.
        Delegation guidance is included only when specialist LLMs were
        registered at construction time.
        Caller-provided system messages are appended from the run context.
        """
        base = self._config.orchestrator_instructions or _DEFAULT_INSTRUCTIONS
        if self._has_specialists:
            base += self._config.delegation_guidance or _DELEGATION_GUIDANCE
        if ctx and hasattr(ctx, "context") and isinstance(ctx.context, dict):
            system_msg = ctx.context.get("system_message")
            if system_msg:
                base = f"{base}\n\n{system_msg}"
        return base

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------

    @staticmethod
    def _prepare_input(
        data: dict[str, Any],
    ) -> tuple[str | None, str | list[dict[str, Any]]]:
        """Convert Chat Completions messages to SDK input items.

        Returns ``(system_message, input_items)`` where *system_message* is
        the merged system/developer text (or ``None``) and *input_items* is
        either a list of SDK-compatible dicts or an empty string when no
        non-system messages are present.

        Most messages pass through untouched via ``EasyInputMessageParam``.
        Only ``assistant`` messages with ``tool_calls`` and ``tool`` result
        messages are restructured (field rename, no semantic change).
        """
        messages = data.get("messages", [])
        system_parts: list[str] = []
        input_items: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role")

            if role in ("system", "developer"):
                content = msg.get("content", "")
                if isinstance(content, str):
                    system_parts.append(content)
                elif isinstance(content, list):
                    parts = [
                        p.get("text", "")
                        for p in content
                        if isinstance(p, dict) and p.get("type") == "text"
                    ]
                    system_parts.append(" ".join(parts))
                continue

            if role == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    input_items.append({
                        "type": "function_call",
                        "call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    })
                if msg.get("content"):
                    input_items.append({"role": "assistant", "content": msg["content"]})
                continue

            if role == "tool":
                input_items.append({
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": msg.get("content", ""),
                })
                continue

            input_items.append(msg)

        system_message = "\n\n".join(system_parts) if system_parts else None
        if not input_items:
            return system_message, ""
        return system_message, input_items

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_response(
        final_output: str,
        model: str,
        response_id: str | None = None,
        usage: CompletionUsage | None = None,
    ) -> ChatCompletion:
        """Wrap agent output in a Chat Completions response object."""
        return ChatCompletion(
            id=response_id or f"chatcmpl-orch-{uuid.uuid4().hex[:12]}",
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=[
                Choice(
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content=final_output,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )

    @staticmethod
    def _extract_usage(result: Any) -> CompletionUsage | None:
        """Aggregate token usage across all ``RunResult.raw_responses``."""
        try:
            total_input = 0
            total_output = 0
            for resp in result.raw_responses:
                if hasattr(resp, "usage") and resp.usage:
                    total_input += resp.usage.input_tokens
                    total_output += resp.usage.output_tokens
            if total_input > 0 or total_output > 0:
                return CompletionUsage(
                    prompt_tokens=total_input,
                    completion_tokens=total_output,
                    total_tokens=total_input + total_output,
                )
        except Exception:
            logger.debug("Could not extract usage from RunResult", exc_info=True)
        return None

    def _record_stats(self, result: Any) -> None:
        """Record request count for a completed ``RunResult``.

        Per-model token usage is recorded automatically by the
        ``_StatsTrackingModel`` wrappers around each model (orchestrator
        and specialists).  This method only increments the top-level
        request counter.
        """
        with self._stats_lock:
            self._stats.record_request()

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
        logger.info("Orchestrator stats reset")

    def get_endpoint(self) -> "NemoSwitchyardEndpoint | None":
        """Contribute the ``/v1/routing/stats`` endpoint."""
        from nemo_switchyard.server.endpoints.routing_stats_endpoint import (
            RoutingStatsEndpoint,
        )
        return RoutingStatsEndpoint(self)

    # ------------------------------------------------------------------
    # Strategy interface
    # ------------------------------------------------------------------

    def _run_and_build(self, ctx: "ProxyContext", result: Any) -> ChatCompletion:
        """Common post-processing for both sync and async paths."""
        usage = self._extract_usage(result)
        self._record_stats(result)
        response_id = getattr(result, "last_response_id", None)
        response = self._build_response(
            final_output=str(result.final_output) if result.final_output is not None else "",
            model=self._config.orchestrator_model,
            response_id=response_id,
            usage=usage,
        )
        ctx.metadata["_proxy_actual_model"] = self._config.orchestrator_model
        return response

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """Sync path — delegates to ``Runner.run_sync``."""
        system_message, input_items = self._prepare_input(data)
        run_context = {"system_message": system_message} if system_message else None
        logger.debug("Orchestrator sync processing %d input items", _item_count(input_items))

        try:
            result = Runner.run_sync(
                self._agent,
                input=input_items,
                context=run_context,
                max_turns=self._config.max_delegation_depth,
            )
        except Exception as e:
            logger.error("Orchestrator sync run failed: %s: %s", type(e).__name__, e)
            raise

        return self._run_and_build(ctx, result)

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Async path — delegates to ``Runner.run`` or ``Runner.run_streamed``."""
        system_message, input_items = self._prepare_input(data)
        run_context = {"system_message": system_message} if system_message else None
        logger.debug("Orchestrator async processing %d input items", _item_count(input_items))

        if data.get("stream"):
            result = Runner.run_streamed(
                self._agent,
                input=input_items,
                context=run_context,
                max_turns=self._config.max_delegation_depth,
            )
            return self._astream(ctx, result)

        try:
            result = await Runner.run(
                self._agent,
                input=input_items,
                context=run_context,
                max_turns=self._config.max_delegation_depth,
            )
        except Exception as e:
            logger.error("Orchestrator async run failed: %s: %s", type(e).__name__, e)
            raise

        return self._run_and_build(ctx, result)

    async def _astream(self, ctx: "ProxyContext", result: Any) -> Any:
        """Yield ``ChatCompletionChunk`` objects from a streamed run result."""
        stream_id = f"chatcmpl-orch-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model = self._config.orchestrator_model

        async for event in result.stream_events():
            if (
                event.type == "raw_response_event"
                and hasattr(event, "data")
                and getattr(event.data, "type", None) == "response.output_text.delta"
            ):
                yield ChatCompletionChunk(
                    id=stream_id,
                    object="chat.completion.chunk",
                    created=created,
                    model=model,
                    choices=[
                        ChunkChoice(
                            index=0,
                            delta=ChoiceDelta(content=event.data.delta, role="assistant"),
                            finish_reason=None,
                        )
                    ],
                )

        usage = self._extract_usage(result)
        self._record_stats(result)
        ctx.metadata["_proxy_actual_model"] = model
        yield ChatCompletionChunk(
            id=stream_id,
            object="chat.completion.chunk",
            created=created,
            model=model,
            choices=[
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(content=None),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )


def _item_count(items: str | list[Any]) -> int:
    return 0 if isinstance(items, str) else len(items)
