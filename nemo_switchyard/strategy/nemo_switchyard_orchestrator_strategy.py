"""Orchestrator strategy using the OpenAI Agents SDK."""

import logging
import time
import uuid
from typing import TYPE_CHECKING, Any

from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    set_default_openai_api,
    set_tracing_disabled,
)
from openai import AsyncOpenAI
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice

from nemo_switchyard.nemo_switchyard_orchestrator_strategy_config import (
    NemoSwitchyardOrchestratorStrategyConfig,
)
from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.proxy_context import ProxyContext

logger = logging.getLogger(__name__)

_DEFAULT_INSTRUCTIONS = (
    "You are a general-purpose assistant. "
    "Answer the user's question directly and helpfully."
)


class NemoSwitchyardOrchestratorStrategy(NemoSwitchyardStrategy):
    """Orchestrator strategy backed by the OpenAI Agents SDK.

    Replaces ``NemoSwitchyardOpenAIClientStrategy`` in the strategy chain.
    Instead of a single LLM call, it runs an Agents SDK execution loop that
    can answer directly, invoke tools, or delegate to specialist agents.

    **Phase 1** — direct response only.  No tools, no specialist delegation.
    The orchestrator model answers all requests via ``Runner.run()``.
    """

    def __init__(self, config: NemoSwitchyardOrchestratorStrategyConfig) -> None:
        self._config = config

        set_default_openai_api("chat_completions")
        set_tracing_disabled(True)

        client_kwargs: dict[str, Any] = {}
        if config.orchestrator_api_key:
            client_kwargs["api_key"] = config.orchestrator_api_key
        if config.orchestrator_base_url:
            client_kwargs["base_url"] = config.orchestrator_base_url

        client = AsyncOpenAI(**client_kwargs)
        model = OpenAIChatCompletionsModel(
            model=config.orchestrator_model,
            openai_client=client,
        )

        self._agent = Agent(
            name="orchestrator",
            model=model,
            instructions=_DEFAULT_INSTRUCTIONS,
        )

        logger.info(
            "Orchestrator strategy initialized: model=%s, base_url=%s",
            config.orchestrator_model,
            config.orchestrator_base_url or "<default>",
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_user_message(data: dict[str, Any]) -> str:
        """Return the last user message from a Chat Completions request."""
        messages = data.get("messages", [])
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                return " ".join(parts)
            return str(content)
        return ""

    @staticmethod
    def _build_response(
        final_output: str,
        model: str,
        usage: CompletionUsage | None = None,
    ) -> ChatCompletion:
        """Wrap agent output in a Chat Completions response object."""
        return ChatCompletion(
            id=f"chatcmpl-orch-{uuid.uuid4().hex[:12]}",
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

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """Sync path — delegates to ``Runner.run_sync``."""
        user_message = self._extract_user_message(data)
        logger.debug("Orchestrator sync processing: %s...", user_message[:100])

        try:
            result = Runner.run_sync(self._agent, input=user_message)
        except Exception as e:
            logger.error("Orchestrator sync run failed: %s: %s", type(e).__name__, e)
            raise

        usage = self._extract_usage(result)
        response = self._build_response(
            final_output=str(result.final_output) if result.final_output is not None else "",
            model=self._config.orchestrator_model,
            usage=usage,
        )
        ctx.metadata["_proxy_actual_model"] = self._config.orchestrator_model
        return response

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """Async path — delegates to ``Runner.run``."""
        user_message = self._extract_user_message(data)
        logger.debug("Orchestrator async processing: %s...", user_message[:100])

        try:
            result = await Runner.run(self._agent, input=user_message)
        except Exception as e:
            logger.error("Orchestrator async run failed: %s: %s", type(e).__name__, e)
            raise

        usage = self._extract_usage(result)
        response = self._build_response(
            final_output=str(result.final_output) if result.final_output is not None else "",
            model=self._config.orchestrator_model,
            usage=usage,
        )
        ctx.metadata["_proxy_actual_model"] = self._config.orchestrator_model
        return response
