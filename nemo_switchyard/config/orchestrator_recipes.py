"""Pre-built orchestrator configurations for common workloads."""

from __future__ import annotations

from nemo_switchyard.config.orchestrator import (
    ModelDescriptor,
    NemoSwitchyardOrchestratorStrategyConfig,
)
from nemo_switchyard.config.routellm import (
    ModelBackendConfig,
    ModelConfig,
)


def _backend(
    api_key: str | None, api_base: str | None,
) -> ModelBackendConfig | None:
    if api_base or api_key:
        return ModelBackendConfig(api_base=api_base, api_key=api_key)
    return None


class OrchestratorRecipeFactory:
    """Factory for pre-built orchestrator configurations.

    Each static method returns a fully populated
    :class:`NemoSwitchyardOrchestratorStrategyConfig` with specialists
    described by capability.  The orchestrator picks the right specialist
    based on the task, not based on cost tier.

    Example::

        config = OrchestratorRecipeFactory.tb2(
            api_key="sk-...",
            api_base="https://inference-api.nvidia.com/v1",
        )
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes
        proxy = NemoSwitchyardRecipes.orchestrator_recipe(config=config)
    """

    @staticmethod
    def tb2(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "openai/openai/gpt-5.2",
        specialists: list[ModelDescriptor] | None = None,
        max_delegation_depth: int = 3,
    ) -> NemoSwitchyardOrchestratorStrategyConfig:
        """TerminalBench 2.0 — systems / terminal workload.

        The orchestrator handles complex tasks directly.  One specialist
        is provided for routine tasks.

        Default specialist (overridable via *specialists*):
          - ``quick_tasks`` (Nemotron-v3): routine shell commands, file
            operations, boilerplate code.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [
                ModelDescriptor(
                    model_id="nvidia/nvidia/nemotron-3-super-v3",
                    tool_name="quick_tasks",
                    description=(
                        "Specialist for routine and straightforward tasks: "
                        "simple shell commands, file operations, boilerplate "
                        "code generation, factual lookups, and quick answers "
                        "that don't require deep reasoning."
                    ),
                    instructions=(
                        "You are a specialist for quick, routine tasks in a "
                        "Linux terminal environment. Be concise and direct. "
                        "If the task includes a required response format "
                        "(JSON schema, structured output, etc.), you MUST "
                        "follow it exactly."
                    ),
                    config=ModelConfig(
                        max_output_tokens=16_000, backend=backend,
                    ),
                ),
            ]

        return NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_instructions=(
                "You are an expert software engineer and systems "
                "administrator. Follow the user's instructions precisely, "
                "including any response format requirements (JSON schemas, "
                "structured output, etc.). Think step by step. "
                "Be concise and actionable."
            ),
            delegation_guidance=(
                "\n\nYou have access to a specialist LLM as a tool. "
                "Read the specialist's description to understand what it is "
                "good at.\n"
                "- Handle complex tasks yourself: multi-step debugging, "
                "designing algorithms, architectural decisions, intricate "
                "system administration, and problems requiring deep "
                "reasoning.\n"
                "- Delegate routine tasks to the specialist: simple shell "
                "commands, file operations, boilerplate code, factual "
                "lookups.\n\n"
                "When delegating, pass the full task context — include "
                "any response format constraints the user specified."
            ),
            default_specialist_instructions=(
                "You are an expert software engineer and systems "
                "administrator handling a delegated subtask. Provide a "
                "precise, complete answer. If the task includes a required "
                "response format (JSON schema, structured output, etc.), "
                "you MUST follow it exactly. Do not add commentary outside "
                "the requested format."
            ),
        )

    @staticmethod
    def swe_bench(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "openai/openai/gpt-5.2",
        specialists: list[ModelDescriptor] | None = None,
        max_delegation_depth: int = 3,
    ) -> NemoSwitchyardOrchestratorStrategyConfig:
        """SWE-bench — code repair / debugging workload.

        The orchestrator handles complex bug analysis directly.  One
        specialist is provided for straightforward code tasks.

        Default specialist (overridable via *specialists*):
          - ``quick_edits`` (Nemotron-v3): simple patches, test lookups,
            code search queries.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [
                ModelDescriptor(
                    model_id="nvidia/nvidia/nemotron-3-super-v3",
                    tool_name="quick_edits",
                    description=(
                        "Specialist for straightforward code tasks: simple "
                        "patches, single-file edits, test lookups, grep-style "
                        "searches, boilerplate edits, and quick factual "
                        "questions about the codebase."
                    ),
                    instructions=(
                        "You are a specialist for quick code edits and "
                        "lookups. Produce clean, minimal diffs. If the task "
                        "includes a required response format, follow it "
                        "exactly."
                    ),
                    config=ModelConfig(
                        max_output_tokens=16_000, backend=backend,
                    ),
                ),
            ]

        return NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_instructions=(
                "You are an expert software engineer specializing in "
                "debugging and code repair. Read diffs and code carefully. "
                "Produce minimal, correct patches. Follow the user's "
                "instructions precisely, including any response format "
                "requirements. Think step by step."
            ),
            delegation_guidance=(
                "\n\nYou have access to a specialist LLM as a tool. "
                "Read the specialist's description to understand what it is "
                "good at.\n"
                "- Handle complex tasks yourself: root-cause analysis, "
                "cross-file reasoning, architectural refactors, multi-step "
                "code repair requiring deep understanding.\n"
                "- Delegate straightforward tasks to the specialist: simple "
                "patches, test lookups, grep-style searches, boilerplate "
                "edits.\n\n"
                "When delegating, pass the relevant code context and any "
                "response format constraints."
            ),
            default_specialist_instructions=(
                "You are an expert software engineer handling a delegated "
                "code task. Produce clean, minimal diffs. If the task "
                "includes a required response format (JSON schema, "
                "structured output, etc.), you MUST follow it exactly. "
                "Do not add commentary outside the requested format."
            ),
        )

    @staticmethod
    def general(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "openai/openai/gpt-5.2",
        specialists: list[ModelDescriptor] | None = None,
        max_delegation_depth: int = 3,
    ) -> NemoSwitchyardOrchestratorStrategyConfig:
        """General-purpose — planner + simple_tasks specialists.

        Default specialists (overridable via *specialists*):
          - ``planner`` (GPT-5.2): complex reasoning, planning, synthesis.
          - ``simple_tasks`` (Nemotron-v3): quick lookups, formatting,
            boilerplate.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [
                ModelDescriptor(
                    model_id="openai/openai/gpt-5.2",
                    tool_name="planner",
                    description=(
                        "Specialist for complex reasoning and planning: "
                        "breaking down multi-step problems, creating "
                        "strategies, analyzing tradeoffs, synthesizing "
                        "information from multiple sources, and producing "
                        "well-structured final answers."
                    ),
                    instructions=(
                        "You are a specialist for complex reasoning and "
                        "planning. Break problems down step by step. "
                        "Provide thorough, well-structured answers."
                    ),
                    config=ModelConfig(
                        max_output_tokens=128_000, backend=backend,
                    ),
                ),
                ModelDescriptor(
                    model_id="nvidia/nvidia/nemotron-3-super-v3",
                    tool_name="simple_tasks",
                    description=(
                        "Specialist for straightforward execution: simple "
                        "lookups, quick calculations, text formatting, "
                        "boilerplate generation, factual questions, and "
                        "tasks that don't require multi-step reasoning."
                    ),
                    instructions=(
                        "You are a specialist for quick, straightforward "
                        "tasks. Be concise and direct."
                    ),
                    config=ModelConfig(
                        max_output_tokens=16_000, backend=backend,
                    ),
                ),
            ]

        return NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_instructions=(
                "You are a helpful, general-purpose assistant. "
                "Answer the user's question directly and helpfully."
            ),
            delegation_guidance=(
                "\n\nYou have access to specialist LLMs as tools. "
                "Read each specialist's description to understand what it "
                "is good at, and pick the one best suited for the current "
                "task. Delegate when a specialist's described strengths "
                "match the task. Answer directly only for trivial "
                "follow-ups."
            ),
            default_specialist_instructions=(
                "You are a helpful assistant handling a delegated task. "
                "Provide a clear, complete answer."
            ),
        )
