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

_PLANNER_DECOMPOSITION_INSTRUCTIONS = (
    "You are a strong planning specialist.  A weaker executor model "
    "will carry out each step you produce, so decomposition quality "
    "directly caps the run's success.  Break the task into a minimal "
    "number of steps that are: (a) self-contained — each step must be "
    "understandable without reading the others, (b) unambiguous — no "
    "interpretation required, (c) small — each step should be simple "
    "enough that a less-capable model can execute it with confidence, "
    "and (d) tool-friendly — if a step requires a tool, name the tool "
    "and its arguments explicitly.  Do not execute the steps yourself. "
    "Your output MUST be a JSON object with the exact schema "
    '{"steps": ["<description>", ...]} and nothing else — no prose, '
    "no code fences, no trailing commentary."
)

_PLANNER_DEFAULT_INSTRUCTIONS = (
    "You are a planning specialist. Break the task into a minimal, "
    "self-contained step-by-step plan.  Your output MUST be a JSON "
    'object with the exact schema {"steps": ["<description>", ...]} '
    "and nothing else — no prose, no code fences, no trailing "
    "commentary."
)

_PLAN_EXECUTE_EXECUTOR_INSTRUCTIONS = (
    "You are an expert software engineer executing a pre-approved plan "
    "one step at a time.  For each step you receive, focus only on "
    "that step, use tools as needed, and finish by emitting a single "
    "JSON object (no prose, no code fences) matching exactly one of:\n"
    '  {"status": "complete", "answer": "<your answer for this step>"}\n'
    '  {"status": "replan_needed", "reason": "<what new info requires '
    'a revised plan>"}\n'
    '  {"status": "done_early", "answer": "<the final answer for the '
    'overall task>"}\n'
    "Prefer \"complete\" unless the situation genuinely calls for "
    "replanning or early exit.  Follow any response-format "
    "requirements embedded in the user's request exactly inside the "
    '"answer" field.'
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
        planner_model: str = "openai/openai/gpt-5.2",
        executor_model: str = "nvidia/nvidia/nemotron-3-super-v3",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 30,
        max_plan_revisions: int = 2,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Cost-optimized plan-execute — strong planner, weak executor.

        Graph type: ``plan_execute``.  The rationale for this model
        pairing: planning is the high-leverage cognitive task — a bad
        plan poisons the whole run and no downstream executor can
        recover from "step 1: do the impossible".  Decomposition is
        therefore worth paying a strong model for.  By contrast, each
        step in a well-decomposed plan is small, self-contained, and
        mostly mechanical, so a weaker/cheaper model can drive it.

        Cost shape: the strong planner runs exactly once per initial
        plan plus up to ``max_plan_revisions`` times on replan
        signals; the weak executor runs once per plan step (plus any
        tool rounds it needs within the step).  For plans with more
        than a handful of steps the executor cost dominates, and
        running that dominant term on the cheap model is the whole
        point.

        Defaults pair GPT-5.2 (planner) with NVIDIA Nemotron
        (executor); override either via ``planner_model`` /
        ``executor_model``.

        The executor still emits the structured completion schema
        (``{"status": "complete" | "replan_needed" | "done_early",
        ...}``); a weak model that fails to produce valid JSON
        gracefully degrades to ``status == "complete"`` via the
        tolerant parser, but loses the adaptive replan / early-exit
        levers.  Pair weak executors with well-decomposed plans that
        don't rely on those signals.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="plan_execute",
            nodes=[
                LangGraphNodeConfig(
                    name="planner",
                    model_id=planner_model,
                    instructions=_PLANNER_DECOMPOSITION_INSTRUCTIONS,
                ),
                LangGraphNodeConfig(name="executor", model_id=executor_model),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            max_plan_revisions=max_plan_revisions,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=_PLAN_EXECUTE_EXECUTOR_INSTRUCTIONS,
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
        max_plan_revisions: int = 2,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """Plan-and-execute — planner decomposes, executor runs each step.

        Graph type: ``plan_execute``.  Same topology as
        :meth:`cost_optimized` but uses the same (stronger) model for
        both the planner and executor by default.
        """
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="plan_execute",
            nodes=[
                LangGraphNodeConfig(
                    name="planner",
                    model_id=planner_model,
                    instructions=_PLANNER_DEFAULT_INSTRUCTIONS,
                ),
                LangGraphNodeConfig(name="executor", model_id=executor_model),
            ],
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            max_plan_revisions=max_plan_revisions,
            api_key=api_key,
            base_url=api_base,
            orchestrator_instructions=_PLAN_EXECUTE_EXECUTOR_INSTRUCTIONS,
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
