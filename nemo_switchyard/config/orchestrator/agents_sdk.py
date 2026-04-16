"""Configuration for the Orchestrator strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nemo_switchyard.config.routellm import (
    ModelConfig,
    ReasoningEffortPolicy,
)


@dataclass
class ModelDescriptor:
    """Describes an LLM for wrapping as an SDK model and agent-tool.

    Reuses ModelBackendConfig and ModelConfig from the RouteLLM strategy config
    to keep per-model parameters consistent across strategies.

    Attributes:
        model_id: Identifier used by the provider's API (e.g., ``"gpt-4o"``,
            ``"qwen-72b"``).
        config: Per-model capability and backend connection config.
        description: Description for the agent-tool.  If not provided,
            auto-generated from *model_id*.
        tool_name: Custom tool name exposed to the orchestrator.  Defaults to
            a sanitized form of *model_id*.
        instructions: System prompt for the specialist agent.  Defaults to a
            generic assistant prompt when ``None``.
    """

    model_id: str
    config: ModelConfig = field(default_factory=ModelConfig)
    description: str | None = None
    tool_name: str | None = None
    instructions: str | None = None

    def to_sdk_model(self) -> Any:
        """Construct an ``OpenAIChatCompletionsModel`` from this descriptor.

        Returns an SDK model backed by an ``AsyncOpenAI`` client configured
        with the backend's *api_base*, *api_key*, and *timeout*.  When the
        backend specifies a *model_name* override, that name is used for the
        underlying API call instead of *model_id*.
        """
        from agents import OpenAIChatCompletionsModel
        from openai import AsyncOpenAI

        client_kwargs: dict[str, Any] = {}
        if self.config.backend:
            if self.config.backend.api_base:
                client_kwargs["base_url"] = self.config.backend.api_base
            if self.config.backend.api_key:
                client_kwargs["api_key"] = self.config.backend.api_key
            if self.config.backend.timeout is not None:
                client_kwargs["timeout"] = self.config.backend.timeout

        client = AsyncOpenAI(**client_kwargs)
        model_name = (
            self.config.backend.model_name
            if self.config.backend and self.config.backend.model_name
            else self.model_id
        )
        return OpenAIChatCompletionsModel(model=model_name, openai_client=client)

    def to_model_settings(self) -> Any:
        """Convert model config fields to SDK ``ModelSettings``.

        Maps *max_output_tokens* → ``max_tokens`` and
        *reasoning_effort_policy* ``FORCE_*`` → ``Reasoning(effort=...)``.
        ``STRIP`` and ``PASSTHROUGH`` leave reasoning unset (the SDK
        default — no ``reasoning`` param sent to the backend).
        """
        from agents import ModelSettings
        from agents.model_settings import Reasoning

        kwargs: dict[str, Any] = {}
        if self.config.max_output_tokens is not None:
            kwargs["max_tokens"] = self.config.max_output_tokens

        policy = self.config.reasoning_effort_policy
        _FORCE_MAP = {
            ReasoningEffortPolicy.FORCE_HIGH: "high",
            ReasoningEffortPolicy.FORCE_MEDIUM: "medium",
            ReasoningEffortPolicy.FORCE_LOW: "low",
        }
        if policy in _FORCE_MAP:
            kwargs["reasoning"] = Reasoning(effort=_FORCE_MAP[policy])

        return ModelSettings(**kwargs)


@dataclass
class SpecialistAgentSpec:
    """Optional override for how a declared model is wrapped as an agent-tool.

    By default, the orchestrator auto-generates agent-tools from
    ``ModelDescriptor`` alone.  Use *specialist_overrides* in the config
    only when you need to customise the agent's behaviour beyond what
    ``ModelDescriptor`` provides.

    Attributes:
        model_id: Which model this override applies to.
        name: Custom tool name (defaults to *model_id*).
        description: Custom tool description.
        instructions: Custom system prompt for the specialist agent.
    """

    model_id: str
    name: str | None = None
    description: str | None = None
    instructions: str | None = None


@dataclass
class NemoSwitchyardAgentsSdkOrchestratorStrategyConfig:
    """Configuration for :class:`NemoSwitchyardAgentsSdkOrchestratorStrategy`.

    Attributes:
        orchestrator_model: Model name for the main orchestrator agent.
        available_models: LLMs declared by the user.  Each is wrapped as
            an agent-tool at construction time.
        orchestrator_api_key: API key for the orchestrator model endpoint.
            Falls back to ``OPENAI_API_KEY`` env var when ``None``.
        orchestrator_base_url: Base URL for the orchestrator model endpoint.
            Falls back to the OpenAI default when ``None``.
        allowed_model_ids: Optional allowlist; if set, only these models
            from *available_models* are wrapped as agent-tools.
        specialist_overrides: Custom specialist definitions that override
            auto-generated agent-tools.
        max_delegation_depth: Maximum agent delegation depth (maps to
            ``max_turns`` in the SDK Runner).
        max_tool_calls: Maximum tool calls per run.  ``None`` = unlimited.
        parallel_tool_calls: Allow the orchestrator to invoke multiple
            specialist tools in a single turn.  When ``True``, the SDK
            executes concurrent ``Agent.as_tool()`` calls via asyncio.
        orchestrator_reasoning_effort: Reasoning effort level for the
            orchestrator model (``"low"``, ``"medium"``, or ``"high"``).
            ``None`` leaves it unset (backend default).
        orchestrator_instructions: Custom orchestrator system prompt.
            ``None`` uses the strategy's built-in default.
        delegation_guidance: Custom delegation guidance appended when
            specialists are present.  ``None`` uses the built-in default.
        default_specialist_instructions: Default system prompt for
            specialist agents.  Per-specialist ``ModelDescriptor.instructions``
            takes precedence.  ``None`` uses the built-in default.
    """

    orchestrator_model: str
    available_models: list[ModelDescriptor] = field(default_factory=list)
    orchestrator_api_key: str | None = None
    orchestrator_base_url: str | None = None
    allowed_model_ids: list[str] | None = None
    specialist_overrides: list[SpecialistAgentSpec] = field(default_factory=list)
    max_delegation_depth: int = 3
    max_tool_calls: int | None = None
    parallel_tool_calls: bool = False
    orchestrator_reasoning_effort: str | None = None
    orchestrator_instructions: str | None = None
    delegation_guidance: str | None = None
    default_specialist_instructions: str | None = None
