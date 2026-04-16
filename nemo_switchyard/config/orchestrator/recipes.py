"""Pre-built LangGraph orchestrator configurations for common workloads.

The Agents SDK recipes (``OrchestratorRoles`` / ``OrchestratorRecipeFactory``)
have been moved to :mod:`nemo_switchyard.deprecated.agents_sdk.recipes`.
"""

from __future__ import annotations

from collections.abc import Callable

from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphNodeConfig,
    MCPServerSpec,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)

_REVIEWER_STRUCTURED_INSTRUCTIONS = (
    "You are a validation specialist. Check the previous assistant "
    "response against the user's request for correctness, completeness, "
    "and format compliance.\n\n"
    "Output ONLY a JSON object with these fields (no prose, no code "
    "fences, no commentary):\n"
    '  "status": "pass" if the response is correct and complete, '
    '"fail" otherwise\n'
    '  "issues": array of specific problems (empty list on pass)\n'
    '  "patch": full corrected response text (null on pass)\n\n'
    "Prefer \"pass\" unless you can identify a concrete defect — "
    "reformatting a correct answer is a regression. When in doubt, "
    'output {"status": "pass", "issues": [], "patch": null}.'
)

_CRITIC_INSTRUCTIONS = (
    "You are a critic. Read the user's request and the assistant's most "
    "recent answer, then decide whether the assistant has fully "
    "completed the task with the correct format.\n\n"
    "Output ONLY a JSON object with these fields (no prose, no code "
    "fences):\n"
    '  "status": "pass" if the answer is correct and complete, '
    '"fail" otherwise\n'
    '  "issues": array of specific defects the executor should fix '
    "(empty list on pass)\n"
    '  "patch": optional short guidance text for the executor '
    "(null on pass; on fail, prefer a concise fix hint over a full "
    "rewrite — the executor has tool access and will do the actual "
    "fixing)\n\n"
    "Only report defects you can justify from the conversation. "
    "Prefer \"pass\" when there is no concrete defect."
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
        "reflexion",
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
        reviewer_model: str = "openai/nvidia/nvidia/nemotron-3-super-v3",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 25,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Generate-review pipeline — executor produces, reviewer validates.

        Graph type: ``evaluator`` (executor → reviewer → END, with an
        END short-circuit if the executor hits ``max_iterations``).

        The reviewer emits a structured ``{status, issues, patch}`` JSON
        object.  The graph keeps the executor's answer on ``"pass"`` (or
        parse failure) and applies ``patch`` only on ``"fail"`` — this
        prevents the classic reviewer-induced regression where a
        reviewer "cleans up" a correct answer into a broken one.

        Default ``reviewer_model`` pairs a GPT-5.2 executor with an
        NVIDIA Nemotron reviewer so the two stages have independent
        failure modes — a same-family reviewer tends to rubber-stamp or
        confabulate.  Override ``reviewer_model`` to pair different
        models.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id=executor_model),
                LangGraphNodeConfig(
                    name="reviewer",
                    model_id=reviewer_model,
                    instructions=_REVIEWER_STRUCTURED_INSTRUCTIONS,
                ),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=(
                "You are an expert assistant. Answer the user's request "
                "directly and completely. Follow all instructions precisely, "
                "including any response format requirements. A second "
                "reviewer model will validate your answer — make your "
                "reasoning and format auditable, and state any assumptions "
                "explicitly."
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

    @staticmethod
    def reflexion(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        executor_model: str = "openai/openai/gpt-5.2",
        critic_model: str = "openai/nvidia/nvidia/nemotron-3-super-v3",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 30,
        max_reflections: int = 2,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Reflexion loop — executor answers, critic critiques, executor retries.

        Graph type: ``reflexion``.  Unlike ``evaluator``, the critic
        never produces the user-facing answer; it only emits a
        structured ``{status, issues, patch}`` verdict.  On ``fail`` and
        with reflections remaining, the critic appends a ``HumanMessage``
        containing the critique and routes back to the executor, which
        retries with tool access and the full conversation history.
        On ``pass`` or when ``max_reflections`` is reached, the graph
        ends with the executor's own final answer.

        This is usually a better choice than ``evaluator_optimizer``
        when the executor has tools: the *executor* — which has the
        tools and caused the defect — gets to fix its own answer,
        rather than a tool-less reviewer guessing at a rewrite.

        Defaults pair a GPT-5.2 executor with an NVIDIA Nemotron critic
        for independent failure modes.  Use ``critic_model`` /
        ``executor_model`` to customise.  ``max_reflections=2`` bounds
        the cost overhead to at most two extra executor turns.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id=executor_model),
                LangGraphNodeConfig(
                    name="critic",
                    model_id=critic_model,
                    instructions=_CRITIC_INSTRUCTIONS,
                ),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            max_reflections=max_reflections,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=(
                "You are an expert software engineer and systems "
                "administrator. Follow the user's instructions precisely. "
                "A critic will review your answer — when you receive "
                "reviewer feedback, address each concrete issue and "
                "revise your answer, keeping the parts that were already "
                "correct. Be concise and actionable."
            ),
        )
