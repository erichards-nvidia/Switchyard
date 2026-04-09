"""Pre-built orchestrator configurations for common workloads."""

from __future__ import annotations

from collections.abc import Callable

from nemo_switchyard.config.orchestrator import (
    ModelDescriptor,
    NemoSwitchyardOrchestratorStrategyConfig,
)
from nemo_switchyard.config.routellm import (
    ModelBackendConfig,
    ModelConfig,
    ReasoningEffortPolicy,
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

    RECIPES: list[str] = ["tb2", "swe_bench", "evaluator_optimizer", "general"]

    @classmethod
    def get(cls, recipe_id: str) -> Callable[..., NemoSwitchyardOrchestratorStrategyConfig]:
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
        planner_model: str = "openai/openai/gpt-5.2",
        generator_model: str = "openai/openai/gpt-5.2",
        evaluator_model: str = "openai/openai/gpt-5.2",
        specialists: list[ModelDescriptor] | None = None,
        max_delegation_depth: int = 10,
        parallel_tool_calls: bool = False,
        orchestrator_reasoning_effort: str | None = "medium",
    ) -> NemoSwitchyardOrchestratorStrategyConfig:
        """Evaluator-Optimizer loop — plan, generate, evaluate, refine.

        The orchestrator drives a multi-turn loop:

        1. **Planner** decomposes the task into a structured approach.
        2. **Generator** produces the response following the plan.
        3. **Evaluator** reviews the output and either approves or returns
           actionable feedback.
        4. On feedback, the orchestrator calls the generator again with
           the evaluator's critique.  The loop repeats until the evaluator
           approves or *max_delegation_depth* is exhausted.

        Default specialists (overridable via *specialists*):
          - ``planner`` (GPT-5.2): task decomposition and approach design.
          - ``generator`` (Nemotron-v3): code / response production.
          - ``evaluator`` (GPT-5.2): quality review and feedback.

        Args:
            planner_model: Model for the planner specialist.
            generator_model: Model for the generator specialist.
            evaluator_model: Model for the evaluator specialist.
            parallel_tool_calls: Allow concurrent specialist invocation.
                Defaults to ``False`` since the eval-opt loop is
                inherently sequential.
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [
                ModelDescriptor(
                    model_id=planner_model,
                    tool_name="planner",
                    description=(
                        "Specialist for task analysis and planning. Call "
                        "this ONCE at the start of each request. It "
                        "decomposes a task into a clear, step-by-step "
                        "approach. Do NOT call again on retries \u2014 the "
                        "plan is fixed; only the generator iterates."
                    ),
                    instructions=(
                        "You are a planning specialist. Given a task, "
                        "produce a concise, actionable plan:\n"
                        "1. Restate the goal in one sentence.\n"
                        "2. List the concrete steps to achieve it.\n"
                        "3. Identify risks, edge cases, or constraints.\n"
                        "4. State clear acceptance criteria.\n\n"
                        "Do NOT produce code or patches — only the plan. "
                        "If the task includes a required response format, "
                        "note it in the acceptance criteria so the "
                        "generator follows it."
                    ),
                    config=ModelConfig(
                        max_output_tokens=16_000, backend=backend,
                    ),
                ),
                ModelDescriptor(
                    model_id=generator_model,
                    tool_name="generator",
                    description=(
                        "Specialist for producing code, patches, configs, "
                        "shell commands, or any concrete output. Call this "
                        "AFTER the planner has provided a plan. Pass the "
                        "plan and full task context. On subsequent "
                        "iterations, also pass the evaluator's feedback "
                        "so the generator can address specific issues."
                    ),
                    instructions=(
                        "You are a generator specialist. You receive a "
                        "task, a plan, and optionally a PREVIOUS ATTEMPT "
                        "with EVALUATOR FEEDBACK.\n\n"
                        "If evaluator feedback is provided:\n"
                        "- This is a RETRY. Your previous output was "
                        "rejected for specific reasons.\n"
                        "- Address EVERY point in the feedback before "
                        "anything else.\n"
                        "- Do not start from scratch \u2014 fix the "
                        "specific issues in your previous output.\n"
                        "- If a format issue was flagged, fix it exactly.\n\n"
                        "If no feedback is provided:\n"
                        "- This is the first attempt. Follow the plan.\n\n"
                        "Always:\n"
                        "- Produce clean, complete output.\n"
                        "- If the task includes a required response format "
                        "(JSON schema, structured output, etc.), you MUST "
                        "follow it exactly."
                    ),
                    config=ModelConfig(
                        max_output_tokens=32_000,
                        backend=backend,
                        reasoning_effort_policy=ReasoningEffortPolicy.FORCE_MEDIUM,
                    ),
                ),
                ModelDescriptor(
                    model_id=evaluator_model,
                    tool_name="evaluator",
                    description=(
                        "Specialist for reviewing generator output against "
                        "the plan and acceptance criteria. Call this AFTER "
                        "the generator has produced output. Pass the "
                        "original task, the plan, and the generator's "
                        "output. The evaluator either APPROVES or returns "
                        "specific, actionable feedback for the next "
                        "generator iteration."
                    ),
                    instructions=(
                        "You are an evaluator specialist. You review "
                        "output produced by a generator against the "
                        "original task and plan.\n\n"
                        "Check for:\n"
                        "- Correctness: does the output solve the task?\n"
                        "- Completeness: are all plan steps addressed?\n"
                        "- Edge cases: are risks from the plan handled?\n"
                        "- Format compliance: does it match any required "
                        "response format?\n\n"
                        "Respond with one of:\n"
                        "- APPROVED: <brief summary of why it passes>\n"
                        "- FEEDBACK: <numbered list of specific issues to "
                        "fix, each with a concrete suggestion>\n\n"
                        "Be concise. Do not rewrite the solution — only "
                        "state what needs to change and why."
                    ),
                    config=ModelConfig(
                        max_output_tokens=8_000, backend=backend,
                    ),
                ),
            ]

        return NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            parallel_tool_calls=parallel_tool_calls,
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
            orchestrator_instructions=(
                "You are an orchestrator that drives a structured "
                "plan-generate-evaluate loop to produce high-quality "
                "output. Follow the user's instructions precisely, "
                "including any response format requirements."
            ),
            delegation_guidance=(
                "\n\nYou have three specialist tools: planner, generator, "
                "and evaluator. Follow this protocol:\n\n"
                "STEP 1 \u2014 PLAN (once): Call `planner` with the full "
                "task description. Save the plan. Do NOT call `planner` "
                "again for this request \u2014 the plan is fixed.\n\n"
                "STEP 2 \u2014 GENERATE: Call `generator` with:\n"
                "  - The full task description\n"
                "  - The plan from step 1\n"
                "  - If this is a retry: the PREVIOUS attempt and the "
                "evaluator\u2019s FEEDBACK (see step 4)\n\n"
                "STEP 3 \u2014 EVALUATE: Call `evaluator` with:\n"
                "  - The full task description\n"
                "  - The plan\n"
                "  - The generator\u2019s output\n"
                "The evaluator responds APPROVED or FEEDBACK.\n\n"
                "STEP 4 \u2014 ITERATE (if FEEDBACK): Call `generator` "
                "again. You MUST include ALL of:\n"
                "  - The full task description\n"
                "  - The plan\n"
                "  - The PREVIOUS generator output that was rejected\n"
                "  - The evaluator\u2019s FEEDBACK verbatim\n"
                "Then call `evaluator` on the new output. Repeat steps "
                "3\u20134 up to 2 more times (3 generate attempts max).\n\n"
                "STEP 5 \u2014 RETURN: Return the generator\u2019s latest "
                "output as your final answer. Do NOT add wrapper "
                "commentary \u2014 return it directly.\n\n"
                "CRITICAL \u2014 context forwarding:\n"
                "Each specialist can ONLY see the text you pass in the "
                "tool call. It has NO memory of prior calls. You MUST "
                "include in EVERY tool call:\n"
                "1. The complete task description.\n"
                "2. ALL response format requirements VERBATIM (copy them "
                "exactly, do NOT summarize).\n"
                "3. For generator retries: the previous attempt AND the "
                "evaluator\u2019s feedback. This is how the generator "
                "learns from failures. Without it, the generator will "
                "repeat the same mistakes."
            ),
            default_specialist_instructions=(
                "You are a specialist handling a delegated subtask. "
                "Follow your role-specific instructions precisely."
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
        orchestrator_reasoning_effort: str | None = None,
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
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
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
                "follow-ups.\n\n"
                "CRITICAL — the specialist can ONLY see the text you "
                "pass in the tool call. It has NO access to the "
                "conversation history, system prompt, or prior messages. "
                "You MUST include in your tool call:\n"
                "1. The complete task description.\n"
                "2. ALL response format requirements VERBATIM (JSON "
                "schemas, field names, structural constraints). Do NOT "
                "summarize — copy them exactly.\n"
                "3. Any relevant context from prior messages."
            ),
            default_specialist_instructions=(
                "You are a helpful assistant handling a delegated task. "
                "Provide a clear, complete answer."
            ),
        )
