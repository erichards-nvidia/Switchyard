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

import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    set_tracing_disabled,
)
from openai import AsyncOpenAI
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta

from nemo_switchyard.config.nemo_switchyard_orchestrator_strategy_config import (
    NemoSwitchyardOrchestratorStrategyConfig,
)
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext

logger = logging.getLogger(__name__)

# Global SDK setting: disable tracing (no OpenAI platform key needed).
# Called once at import time rather than per-construction.
set_tracing_disabled(True)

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
    "When delegating, pass the full task context to the specialist — "
    "include any response format constraints the user specified."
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


class NemoSwitchyardOrchestratorStrategy(NemoSwitchyardStrategy):
    """Orchestrator strategy backed by the OpenAI Agents SDK.

    Replaces ``NemoSwitchyardOpenAIClientStrategy`` in the strategy chain.
    Instead of a single LLM call, it runs an Agents SDK execution loop that
    can answer directly, invoke tools, or delegate to specialist agents.

    Each ``ModelDescriptor`` in ``config.available_models`` is wrapped as a
    specialist ``Agent`` and exposed via ``Agent.as_tool()``.  The SDK's
    ``Runner`` self-resolves agent-tool calls in a nested execution loop,
    transparent to the client.
    """

    def __init__(self, config: NemoSwitchyardOrchestratorStrategyConfig) -> None:
        self._config = config

        client_kwargs: dict[str, Any] = {}
        if config.orchestrator_api_key:
            client_kwargs["api_key"] = config.orchestrator_api_key
        if config.orchestrator_base_url:
            client_kwargs["base_url"] = config.orchestrator_base_url

        client = AsyncOpenAI(**client_kwargs)
        orchestrator_model = OpenAIChatCompletionsModel(
            model=config.orchestrator_model,
            openai_client=client,
        )

        # --- Build specialist agent-tools from available_models ---
        tools = []
        for descriptor in config.available_models:
            sdk_model = descriptor.to_sdk_model()
            model_settings = descriptor.to_model_settings()

            specialist = Agent(
                name=descriptor.model_id,
                model=sdk_model,
                model_settings=model_settings,
                instructions=descriptor.instructions or _DEFAULT_SPECIALIST_INSTRUCTIONS,
            )

            tool_name = descriptor.tool_name or _sanitize_tool_name(descriptor.model_id)
            tool_description = descriptor.description or f"Delegate to {descriptor.model_id}"

            tools.append(specialist.as_tool(
                tool_name=tool_name,
                tool_description=tool_description,
            ))

        self._has_specialists = len(tools) > 0

        self._agent = Agent(
            name="orchestrator",
            model=orchestrator_model,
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

    def _dynamic_instructions(self, ctx: Any, _agent: Any) -> str:
        """Build orchestrator instructions per-request.

        Delegation guidance is included only when specialist LLMs were
        registered at construction time (``self._has_specialists``).
        This distinguishes specialist agent-tools from regular function
        tools — the guidance is about delegating to other LLMs, not
        about calling utility functions.

        Caller-provided system messages are appended from the run context.
        """
        base = _DEFAULT_INSTRUCTIONS
        if self._has_specialists:
            base += _DELEGATION_GUIDANCE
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

    # ------------------------------------------------------------------
    # Strategy interface
    # ------------------------------------------------------------------

    def _run_and_build(self, ctx: "ProxyContext", result: Any) -> ChatCompletion:
        """Common post-processing for both sync and async non-streaming paths."""
        usage = self._extract_usage(result)
        response_id = getattr(result, "last_response_id", None)
        response = self._build_response(
            final_output=str(result.final_output) if result.final_output is not None else "",
            model=self._config.orchestrator_model,
            response_id=response_id,
            usage=usage,
        )
        ctx.metadata["_proxy_actual_model"] = self._config.orchestrator_model
        return response

    async def _stream_response(
        self,
        streamed_result: Any,
        ctx: "ProxyContext",
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Yield ``ChatCompletionChunk`` objects from a streaming SDK run.

        Iterates ``stream_events()`` and converts text-delta events from the
        Responses API format into Chat Completions chunks.  After the stream
        completes, a final chunk with ``finish_reason="stop"`` (and aggregated
        usage) is emitted.
        """
        response_id = f"chatcmpl-orch-{uuid.uuid4().hex[:12]}"
        model = self._config.orchestrator_model
        created = int(time.time())

        async for event in streamed_result.stream_events():
            if event.type != "raw_response_event":
                continue
            data = event.data
            if getattr(data, "type", None) != "response.output_text.delta":
                continue
            yield ChatCompletionChunk(
                id=response_id,
                object="chat.completion.chunk",
                created=created,
                model=model,
                choices=[
                    ChunkChoice(
                        index=0,
                        delta=ChoiceDelta(content=data.delta),
                        finish_reason=None,
                    )
                ],
            )

        usage = self._extract_usage(streamed_result)

        yield ChatCompletionChunk(
            id=response_id,
            object="chat.completion.chunk",
            created=created,
            model=model,
            choices=[
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )
        ctx.metadata["_proxy_actual_model"] = model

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
        """Async path — non-streaming or streaming.

        When ``stream=True`` in the request, uses ``Runner.run_streamed()``
        and returns an async iterator of ``ChatCompletionChunk`` objects.
        Otherwise uses ``Runner.run()`` and returns a ``ChatCompletion``.
        """
        system_message, input_items = self._prepare_input(data)
        run_context = {"system_message": system_message} if system_message else None
        stream = data.get("stream", False)

        if stream:
            logger.debug(
                "Orchestrator streaming %d input items", _item_count(input_items),
            )
            try:
                streamed_result = Runner.run_streamed(
                    self._agent,
                    input=input_items,
                    context=run_context,
                    max_turns=self._config.max_delegation_depth,
                )
            except Exception as e:
                logger.error("Orchestrator stream start failed: %s: %s", type(e).__name__, e)
                raise
            return self._stream_response(streamed_result, ctx)

        logger.debug("Orchestrator async processing %d input items", _item_count(input_items))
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


def _item_count(items: str | list[Any]) -> int:
    return 0 if isinstance(items, str) else len(items)
