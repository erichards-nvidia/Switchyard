"""Pre-built orchestrator configurations for common workloads."""

from __future__ import annotations

from collections.abc import Callable

from nemo_switchyard.config.orchestrator import (
    ModelDescriptor,
    NemoSwitchyardAgentsSdkOrchestratorStrategyConfig,
)
from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphNodeConfig,
    MCPServerSpec,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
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


class OrchestratorRoles:
    """Reusable role definitions for orchestrator recipes.

    Each static method returns a :class:`ModelDescriptor` for a canonical
    role.  Roles are the composable building blocks of orchestrator
    recipes -- two recipes can share a role by calling the same factory
    method, optionally swapping the backing model or output budget.

    Parameters common to all roles:

    * *model_id* -- which LLM backs the role (swap cheap / expensive).
    * *backend* -- endpoint connectivity (``api_base``, ``api_key``).
    * *max_output_tokens* -- per-call output budget.
    """

    @staticmethod
    def quick_tasks(
        model_id: str = "nvidia/nvidia/nemotron-3-super-v3",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 16_000,
    ) -> ModelDescriptor:
        """Terminal / systems specialist -- shell commands, file ops, sysadmin."""
        return ModelDescriptor(
            model_id=model_id,
            tool_name="quick_tasks",
            description=(
                "Specialist for terminal and systems tasks: shell "
                "commands (single or piped), file operations, text "
                "processing (grep, sed, awk), package management, "
                "service management, log inspection, network "
                "diagnostics, cron jobs, permissions, disk usage, "
                "process management, and any task that can be "
                "answered in a single well-crafted response."
            ),
            instructions=(
                "You are a specialist for terminal and systems "
                "tasks in a Linux environment. Be concise and "
                "direct. Provide exact commands, file contents, or "
                "configuration as requested. If the task includes "
                "a required response format (JSON schema, "
                "structured output, etc.), you MUST follow it "
                "exactly."
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def quick_edits(
        model_id: str = "nvidia/nvidia/nemotron-3-super-v3",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 16_000,
    ) -> ModelDescriptor:
        """Code specialist -- simple patches, test lookups, grep searches."""
        return ModelDescriptor(
            model_id=model_id,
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
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def reviewer(
        model_id: str = "openai/openai/gpt-5.2",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 32_000,
    ) -> ModelDescriptor:
        """Reviewer -- validates output for correctness, completeness, format."""
        return ModelDescriptor(
            model_id=model_id,
            tool_name="reviewer",
            description=(
                "Specialist that reviews output for bugs, "
                "missing steps, and format issues, then directly "
                "fixes them. Pass the task, requirements, and "
                "the generator\u2019s output. Returns a "
                "corrected version or UNCHANGED if correct."
            ),
            instructions=(
                "You are a reviewer specialist. You receive a "
                "task description and a draft output.\n\n"
                "Check ONLY for actual errors:\n"
                "- Wrong syntax (typos, broken commands, invalid "
                "JSON structure)\n"
                "- Missing required fields in the response format\n"
                "- Incorrect logic (command would fail or produce "
                "wrong result)\n"
                "- Missing a critical step that would cause failure\n\n"
                "Do NOT change:\n"
                "- Analysis or plan wording (even if you\u2019d "
                "phrase it differently)\n"
                "- Valid commands that use a different approach "
                "than you would choose\n"
                "- Style, tone, or level of detail\n"
                "- Anything that is functionally correct\n\n"
                "If you find an actual error, output the CORRECTED "
                "version in full. Change ONLY the broken parts "
                "\u2014 keep everything else identical.\n\n"
                "If the draft is functionally correct, respond "
                "with exactly: UNCHANGED"
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def planner(
        model_id: str = "openai/openai/gpt-5.2",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 128_000,
    ) -> ModelDescriptor:
        """Planner -- complex reasoning, multi-step decomposition, synthesis."""
        return ModelDescriptor(
            model_id=model_id,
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
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def simple_tasks(
        model_id: str = "nvidia/nvidia/nemotron-3-super-v3",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 16_000,
    ) -> ModelDescriptor:
        """Simple tasks -- lookups, formatting, boilerplate, factual questions."""
        return ModelDescriptor(
            model_id=model_id,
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
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def executor(
        model_id: str = "nvidia/nvidia/nemotron-3-super-v3",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 16_000,
    ) -> ModelDescriptor:
        """Executor -- carries out well-defined tasks from a coordinator."""
        return ModelDescriptor(
            model_id=model_id,
            tool_name="executor",
            description=(
                "Specialist for executing well-defined tasks: writing "
                "code, running commands, producing configurations, "
                "generating text, and any task that has been clearly "
                "specified. Works best with complete, self-contained "
                "instructions."
            ),
            instructions=(
                "You are an executor specialist. You receive clearly "
                "defined tasks and produce precise, complete results. "
                "If the task includes a required response format "
                "(JSON schema, structured output, etc.), you MUST "
                "follow it exactly. Do not add commentary outside "
                "the requested format."
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )


class OrchestratorRecipeFactory:
    """Factory for pre-built orchestrator configurations.

    Each static method returns a fully populated
    :class:`NemoSwitchyardAgentsSdkOrchestratorStrategyConfig` with specialists
    described by capability.  The orchestrator picks the right specialist
    based on the task, not based on cost tier.

    Use :attr:`RECIPES` for the canonical list of recipe IDs, or call
    :meth:`get` to look one up by name.

    Example::

        config = OrchestratorRecipeFactory.get("tb2")(
            api_key="sk-...",
            api_base="https://inference-api.nvidia.com/v1",
        )
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes
        proxy = NemoSwitchyardRecipes.orchestrator_recipe(config=config)
    """

    RECIPES: list[str] = [
        "tb2", "swe_bench", "evaluator_optimizer", "cost_optimized", "plan_execution",
    ]

    @classmethod
    def get(cls, recipe_id: str) -> Callable[..., NemoSwitchyardAgentsSdkOrchestratorStrategyConfig]:
        """Return the factory method for *recipe_id*, or raise ``ValueError``."""
        if recipe_id not in cls.RECIPES:
            raise ValueError(
                f"Unknown orchestrator recipe {recipe_id!r}. "
                f"Available: {cls.RECIPES}"
            )
        return getattr(cls, recipe_id)

    @staticmethod
    def tb2(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "openai/openai/gpt-5.2",
        specialists: list[ModelDescriptor] | None = None,
        max_delegation_depth: int = 3,
        orchestrator_reasoning_effort: str | None = "medium",
    ) -> NemoSwitchyardAgentsSdkOrchestratorStrategyConfig:
        """TerminalBench 2.0 — systems / terminal workload.

        The orchestrator handles complex tasks directly.  One specialist
        is provided for routine tasks.

        Default specialist (overridable via *specialists*):
          - ``quick_tasks`` (Nemotron-v3): routine shell commands, file
            operations, boilerplate code.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [OrchestratorRoles.quick_tasks(backend=backend)]

        return NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
            orchestrator_instructions=(
                "You are an expert software engineer and systems "
                "administrator. Follow the user's instructions precisely, "
                "including any response format requirements (JSON schemas, "
                "structured output, etc.). Think step by step. "
                "Be concise and actionable."
            ),
            delegation_guidance=(
                "\n\nYou have access to a specialist LLM as a tool. "
                "Your DEFAULT behavior is to delegate tasks to the "
                "specialist. Read the specialist's description to "
                "understand what it can handle.\n\n"
                "DELEGATE to the specialist (most tasks):\n"
                "- Single shell commands or short pipelines\n"
                "- File operations, text processing, log inspection\n"
                "- Service/process/package management\n"
                "- Network diagnostics, permissions, disk usage\n"
                "- Writing configs, scripts, or cron jobs\n"
                "- Any task the specialist can answer in one response\n\n"
                "Handle ONLY these yourself:\n"
                "- Multi-step debugging that requires iterating on "
                "intermediate results\n"
                "- Tasks requiring you to synthesize information across "
                "multiple prior conversation turns\n"
                "- Architectural design or complex algorithm development\n\n"
                "CRITICAL — the specialist can ONLY see the text you "
                "pass in the tool call. It has NO access to the "
                "conversation history, system prompt, or prior messages. "
                "You MUST include in your tool call:\n"
                "1. The complete task description.\n"
                "2. ALL response format requirements VERBATIM (JSON "
                "schemas, field names, structural constraints). Do NOT "
                "summarize — copy them exactly.\n"
                "3. Any relevant context from prior messages.\n\n"
                "When in doubt, delegate."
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
        orchestrator_reasoning_effort: str | None = "medium",
    ) -> NemoSwitchyardAgentsSdkOrchestratorStrategyConfig:
        """SWE-bench — code repair / debugging workload.

        The orchestrator handles complex bug analysis directly.  One
        specialist is provided for straightforward code tasks.

        Default specialist (overridable via *specialists*):
          - ``quick_edits`` (Nemotron-v3): simple patches, test lookups,
            code search queries.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [OrchestratorRoles.quick_edits(backend=backend)]

        return NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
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
                "CRITICAL — the specialist can ONLY see the text you "
                "pass in the tool call. It has NO access to the "
                "conversation history, system prompt, or prior messages. "
                "You MUST include in your tool call:\n"
                "1. The complete task description and relevant code.\n"
                "2. ALL response format requirements VERBATIM (JSON "
                "schemas, field names, structural constraints). Do NOT "
                "summarize — copy them exactly.\n"
                "3. Any relevant context from prior messages."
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
    def evaluator_optimizer(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "openai/openai/gpt-5.2",
        reviewer_model: str = "openai/openai/gpt-5.2",
        specialists: list[ModelDescriptor] | None = None,
        max_delegation_depth: int = 4,
        parallel_tool_calls: bool = False,
        orchestrator_reasoning_effort: str | None = "medium",
    ) -> NemoSwitchyardAgentsSdkOrchestratorStrategyConfig:
        """Generate-review pipeline \u2014 orchestrator produces, reviewer checks.

        The orchestrator answers directly (like a normal LLM call),
        then passes its own output through a reviewer that catches
        bugs, missing steps, and format issues.  The reviewer either
        fixes the output in-place or returns UNCHANGED.

        This adds at most 1 specialist call per turn with no feedback
        loop.

        Default specialist (overridable via *specialists*):
          - ``reviewer`` (GPT-5.2): review for bugs/issues and fix.

        Args:
            reviewer_model: Model for the reviewer specialist.
            parallel_tool_calls: Allow concurrent specialist invocation.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [
                OrchestratorRoles.reviewer(reviewer_model, backend=backend),
            ]

        return NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            parallel_tool_calls=parallel_tool_calls,
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
            orchestrator_instructions=(
                "You are an expert assistant. Answer the user\u2019s "
                "request directly and completely. Follow all "
                "instructions precisely, including any response format "
                "requirements (JSON schemas, structured output, etc.)."
            ),
            delegation_guidance=(
                "\n\nYou have a `reviewer` tool. After producing your "
                "answer, call `reviewer` to check it before returning.\n\n"
                "Protocol:\n"
                "1. Produce your answer directly (do NOT use a tool "
                "for this).\n"
                "2. Call `reviewer` with:\n"
                "   - The task description and format requirements\n"
                "   - Your draft answer\n"
                "3. If reviewer returns UNCHANGED, return your "
                "original answer.\n"
                "   If reviewer returns a corrected version, return "
                "that instead.\n\n"
                "Do NOT add wrapper commentary \u2014 return the "
                "final answer directly.\n\n"
                "The reviewer can ONLY see what you pass it. Include "
                "all format requirements VERBATIM."
            ),
            default_specialist_instructions=(
                "You are a specialist handling a delegated subtask. "
                "Follow your role-specific instructions precisely."
            ),
        )

    @staticmethod
    def cost_optimized(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "nvidia/nvidia/nemotron-3-super-v3",
        executor_model: str = "openai/openai/gpt-5.2",
        reviewer_model: str = "nvidia/nvidia/nemotron-3-super-v3",
        specialists: list[ModelDescriptor] | None = None,
        max_delegation_depth: int = 4,
        orchestrator_reasoning_effort: str | None = "medium",
    ) -> NemoSwitchyardAgentsSdkOrchestratorStrategyConfig:
        """Cost-optimized -- expensive orchestrator, cheap executor + reviewer.

        The orchestrator (expensive model) plans and coordinates.  All
        execution is delegated to a cheap executor, then validated by a
        cheap reviewer.  This maximises cheap-model usage while keeping
        planning quality high.

        Default specialists (overridable via *specialists*):
          - ``executor`` (Nemotron-v3): carries out well-defined tasks.
          - ``reviewer`` (Nemotron-v3): validates output for correctness.

        Args:
            executor_model: Model for the executor specialist.
            reviewer_model: Model for the reviewer specialist.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [
                OrchestratorRoles.executor(executor_model, backend=backend),
                OrchestratorRoles.reviewer(reviewer_model, backend=backend),
            ]

        return NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
            orchestrator_instructions=(
                "You are a planning and coordination agent. Your job is "
                "to understand the task, break it into steps, and delegate "
                "all execution to your specialist tools. Follow the user's "
                "instructions precisely, including any response format "
                "requirements (JSON schemas, structured output, etc.)."
            ),
            delegation_guidance=(
                "\n\nYou have two specialist tools:\n"
                "- `executor`: carries out well-defined tasks (code, "
                "commands, text generation, configuration, etc.)\n"
                "- `reviewer`: validates output for correctness, "
                "completeness, and format compliance\n\n"
                "Workflow:\n"
                "1. Analyze the task and plan your approach.\n"
                "2. Delegate execution to `executor` with complete, "
                "self-contained instructions.\n"
                "3. For non-trivial tasks, pass the executor's output "
                "through `reviewer` along with the original requirements.\n"
                "4. If reviewer returns UNCHANGED, use the executor's "
                "output. If reviewer returns a corrected version, use "
                "that instead.\n\n"
                "Do NOT execute tasks yourself \u2014 always delegate to "
                "`executor`. Your role is planning and coordination.\n\n"
                "CRITICAL \u2014 specialists can ONLY see the text you "
                "pass in the tool call. They have NO access to the "
                "conversation history, system prompt, or prior messages. "
                "You MUST include in your tool call:\n"
                "1. The complete task description.\n"
                "2. ALL response format requirements VERBATIM (JSON "
                "schemas, field names, structural constraints). Do NOT "
                "summarize \u2014 copy them exactly.\n"
                "3. Any relevant context from prior messages.\n"
                "4. For reviewer: include both the requirements and "
                "the executor's output to validate."
            ),
            default_specialist_instructions=(
                "You are a specialist handling a delegated subtask. "
                "Provide a precise, complete answer. If the task "
                "includes a required response format (JSON schema, "
                "structured output, etc.), you MUST follow it exactly. "
                "Do not add commentary outside the requested format."
            ),
        )

    @staticmethod
    def plan_execution(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "openai/openai/gpt-5.2",
        executor_model: str = "openai/openai/gpt-5.2",
        specialists: list[ModelDescriptor] | None = None,
        max_delegation_depth: int = 5,
        orchestrator_reasoning_effort: str | None = None,
    ) -> NemoSwitchyardAgentsSdkOrchestratorStrategyConfig:
        """Plan-and-execute — orchestrator plans, executor runs each step.

        The orchestrator decomposes a task into a step-by-step plan,
        delegates each step to an executor specialist, and assembles
        the final result from the individual step outputs.

        Default specialist (overridable via *specialists*):
          - ``executor`` (GPT-5.2): carries out well-defined,
            self-contained steps from the plan.

        Args:
            executor_model: Model for the executor specialist.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [
                OrchestratorRoles.executor(executor_model, backend=backend),
            ]

        return NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
            orchestrator_instructions=(
                "You are an expert software engineer and systems "
                "administrator. Follow the user's instructions precisely, "
                "including any response format requirements (JSON schemas, "
                "structured output, etc.). Think step by step.\n\n"
                "You have an `executor` tool — another capable LLM. "
                "For simple tasks, just do them yourself. For complex "
                "tasks, make a plan and delegate the steps to the "
                "executor. If the executor gives a poor answer, do "
                "it yourself — never get stuck."
            ),
            delegation_guidance=(
                "\n\n## How to work\n\n"
                "1. Explore and understand the problem first.\n"
                "2. Simple tasks (ls, inspecting files, quick commands) "
                "— do them directly.\n"
                "3. Complex tasks — make a plan, then delegate each "
                "step to the executor.\n\n"
                "## When delegating\n\n"
                "The executor can ONLY see the text you pass in the "
                "tool call. It has no conversation history. Include:\n"
                "1. ALL response format requirements VERBATIM.\n"
                "2. The specific task or step instructions.\n"
                "3. Any relevant context or prior observations.\n\n"
                "Frame delegations as direct commands. Never say "
                "'consider if possible' — say 'do this.'"
            ),
            default_specialist_instructions=(
                "You are an expert handling a delegated subtask. "
                "Provide a precise, complete answer. If the task "
                "includes a required response format (JSON schema, "
                "structured output, etc.), you MUST follow it exactly. "
                "Do not add commentary outside the requested format."
            ),
        )


class LangGraphRecipeFactory:
    """Factory for pre-built LangGraph orchestrator configurations.

    Each static method returns a fully populated
    :class:`NemoSwitchyardLangGraphOrchestratorStrategyConfig` with the
    appropriate ``graph_type`` set.

    Use :attr:`RECIPES` for the canonical list of recipe IDs.
    """

    RECIPES: list[str] = [
        "single_agent",
        "coder",
        "evaluator_optimizer",
        "cost_optimized",
        "plan_execution",
    ]

    @classmethod
    def get(
        cls, recipe_id: str,
    ) -> Callable[..., NemoSwitchyardLangGraphOrchestratorStrategyConfig]:
        """Return the factory method for *recipe_id*, or raise ``ValueError``."""
        if recipe_id not in cls.RECIPES:
            raise ValueError(
                f"Unknown LangGraph orchestrator recipe {recipe_id!r}. "
                f"Available: {cls.RECIPES}"
            )
        return getattr(cls, recipe_id)

    @staticmethod
    def single_agent(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        executor_model: str = "openai/openai/gpt-5.2",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 25,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Single-agent executor loop, no built-in tools.

        Graph type: ``executor`` (one executor node looping with the
        tool handler).  Ships with no MCP servers by default — pass
        ``mcp_servers`` to add internal tools, otherwise the graph runs
        purely on client-supplied (external) tools.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="executor",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id=executor_model),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=(
                "You are an expert software engineer and systems "
                "administrator. Follow the user's instructions precisely, "
                "including any response format requirements (JSON schemas, "
                "structured output, etc.). Think step by step. "
                "Be concise and actionable."
            ),
        )

    @staticmethod
    def coder(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        executor_model: str = "openai/openai/gpt-5.2",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 25,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Code-repair / debugging persona, no built-in tools.

        Graph type: ``executor`` (single executor with tool loop).
        Same topology as :meth:`single_agent` but with a system prompt
        tuned for debugging and minimal-diff patches.  Ships with no
        MCP servers by default — pass ``mcp_servers`` to add internal
        tools, otherwise the graph runs purely on client-supplied
        (external) tools.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="executor",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id=executor_model),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=(
                "You are an expert software engineer specializing in "
                "debugging and code repair. Read diffs and code carefully. "
                "Produce minimal, correct patches. Follow the user's "
                "instructions precisely, including any response format "
                "requirements. Think step by step."
            ),
        )

    @staticmethod
    def evaluator_optimizer(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        executor_model: str = "openai/openai/gpt-5.2",
        reviewer_model: str = "openai/openai/gpt-5.2",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 25,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Generate-review pipeline — executor produces, reviewer checks.

        Graph type: ``evaluator`` (executor → reviewer → END).
        The executor answers, then the reviewer validates and fixes.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id=executor_model),
                LangGraphNodeConfig(
                    name="reviewer",
                    model_id=reviewer_model,
                    instructions=(
                        "You are a reviewer. Check the previous response "
                        "for bugs, missing steps, and format issues. If "
                        "correct, repeat it exactly. If not, output the "
                        "corrected version."
                    ),
                ),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=(
                "You are an expert assistant. Answer the user's request "
                "directly and completely. Follow all instructions precisely, "
                "including any response format requirements."
            ),
        )

    @staticmethod
    def cost_optimized(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        planner_model: str = "nvidia/nvidia/nemotron-3-super-v3",
        executor_model: str = "openai/openai/gpt-5.2",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 30,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Cost-optimized plan-execute — cheap planner, expensive executor.

        Graph type: ``plan_execute`` (planner → executor → loop).
        The cheap planner decomposes the task into self-contained
        steps; the expensive executor only runs when actual work is
        required.  This caps the number of expensive-model turns to
        roughly one per plan step while keeping the planning loop
        cheap.

        Defaults pair Nemotron (planner) with GPT-5.2 (executor);
        override either via ``planner_model`` / ``executor_model``.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="plan_execute",
            nodes=[
                LangGraphNodeConfig(
                    name="planner",
                    model_id=planner_model,
                    instructions=(
                        "You are a lightweight planning specialist. "
                        "Break the task into a numbered, minimal "
                        "step-by-step plan that an executor can "
                        "follow without asking clarifying questions. "
                        "Each step should be self-contained and "
                        "actionable. Output ONLY the plan, one step "
                        "per line. Do not execute the steps yourself."
                    ),
                ),
                LangGraphNodeConfig(name="executor", model_id=executor_model),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=(
                "You are an expert software engineer executing a "
                "pre-approved plan. Follow the plan step by step. "
                "Each step is self-contained — execute precisely "
                "what it says without expanding scope. Follow any "
                "response format requirements (JSON schemas, "
                "structured output, etc.) exactly."
            ),
        )

    @staticmethod
    def plan_execution(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        planner_model: str = "openai/openai/gpt-5.2",
        executor_model: str = "openai/openai/gpt-5.2",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 30,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Plan-and-execute — planner decomposes, executor runs each step.

        Graph type: ``plan_execute`` (planner → executor → loop).
        The planner generates a step-by-step plan; the executor works
        through each step with tool access.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="plan_execute",
            nodes=[
                LangGraphNodeConfig(
                    name="planner",
                    model_id=planner_model,
                    instructions=(
                        "You are a planning specialist. Break the task "
                        "into a numbered step-by-step plan. Output ONLY "
                        "the plan, one step per line."
                    ),
                ),
                LangGraphNodeConfig(name="executor", model_id=executor_model),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=(
                "You are an expert software engineer. Follow the plan "
                "step by step. Execute each step precisely."
            ),
        )
