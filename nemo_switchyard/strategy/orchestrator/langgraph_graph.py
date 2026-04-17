"""LangGraph orchestrator graph construction, checkpointer, and MCP lifecycle.

The ``GraphBuilder`` class dispatches ``config.graph_type`` to the right
topology-specific builder.  Shared helpers (``_make_llm``,
``_make_tool_handler``, ``_make_route_after_executor``) eliminate
duplication across builders.

Note on naming: the conditional-edge routing functions (e.g.
``route_after_executor``) are **not agents or LLM calls** — they are
pure-Python predicates that LangGraph invokes on the edge out of a node
to decide the next destination.  In LangGraph / multi-agent literature
"supervisor" denotes a centralized *LLM* orchestrator, so we avoid that
term here to prevent confusion.

All ``langgraph`` and ``langchain_*`` imports are deferred inside
functions so the module can be imported without the optional extras.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Annotated, Any

from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphNodeConfig,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Plan data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanStep:
    """A single step produced by the planner in the ``plan_execute`` topology.

    Strongly typed so the plan's lifecycle is auditable: the state
    records not just which step is "current" but also which have
    completed and what their executor output was.  Frozen so node
    functions must use ``dataclasses.replace`` to mark progress — no
    accidental in-place mutation of the shared state value.

    Attributes:
        description: Instruction emitted by the planner for this step,
            injected into the executor's context by the ``step_setup``
            node as a ``HumanMessage``.
        completed: ``True`` once the executor has emitted a non-tool
            final message for this step.
        result: Executor's final content for this step.  Empty string
            until the step completes; on completion this is the
            ``messages[-1].content`` snapshot from the executor's final
            reply for the step.
    """

    description: str
    completed: bool = False
    result: str = ""


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

def _state_schema() -> type:
    """Build and cache the base TypedDict for graph state.

    Uses the functional ``TypedDict(name, fields)`` syntax instead of a
    class body so types are resolved eagerly at creation time.  This is
    required because ``from __future__ import annotations`` (top of the
    module) makes class-body annotations lazy strings, and LangGraph's
    ``get_type_hints()`` call would then fail to resolve the
    ``add_messages`` name — it's imported inside this function and is
    therefore absent from the module globals that ``get_type_hints``
    uses as the evaluation namespace.
    """
    if hasattr(_state_schema, "_cached"):
        return _state_schema._cached  # type: ignore[attr-defined]

    from typing import TypedDict

    from langgraph.graph import add_messages

    _OrchestratorState = TypedDict("_OrchestratorState", {
        "messages": Annotated[list, add_messages],
        "client_tools": list[dict],
        "internal_tool_names": set[str],
        "iteration": int,
    })

    _state_schema._cached = _OrchestratorState  # type: ignore[attr-defined]
    return _OrchestratorState


def _plan_execute_state_schema() -> type:
    """State schema with strongly typed plan for the plan_execute topology.

    Strong-typing rationale: the planner's output is normalised into
    :class:`PlanStep` dataclasses at plan time, so every downstream node
    *reads state* rather than re-parsing messages.  This removes the
    executor's guesswork about "which step am I on?" and "what was
    produced before?" — both are directly readable from ``plan`` and
    ``current_step_index``.

    Fields:
        messages: Full audit trail (append-only via ``add_messages``).
            The executor does **not** feed this whole list to the LLM;
            see ``executor_node`` for the compact-context build.
        client_tools / internal_tool_names: tool plumbing (shared
            across topologies).
        iteration: LLM-call budget counter (shared across topologies).
        plan: Ordered list of :class:`PlanStep`, source of truth for
            the decomposed task.  On replan, completed steps stay at
            the front and the planner's new steps are appended after
            the current index; see ``planner_node``.
        current_step_index: Index of the step currently being executed.
            Equals ``len(plan)`` exactly when every step is done.
        task_message_count: Snapshot of ``len(messages)`` at the moment
            the planner first ran.  Used by ``executor_node`` to slice
            out the user's original task (the "original context") from
            ``messages`` — everything before this index.
        step_start_message_index: Index in ``messages`` at which the
            current step's messages begin.  Set by ``step_setup`` each
            time a new step starts.  Used by ``executor_node`` to
            include only the current step's tool-loop chatter in the
            LLM context, not all prior steps' chatter.
        plan_revisions: Number of times the planner has been re-invoked
            mid-plan in response to a ``replan_needed`` executor
            verdict.  Capped by ``config.max_plan_revisions``.

    Uses the functional ``TypedDict`` syntax for the same reason as
    :func:`_state_schema` — see that function's docstring for details.
    """
    if hasattr(_plan_execute_state_schema, "_cached"):
        return _plan_execute_state_schema._cached  # type: ignore[attr-defined]

    from typing import TypedDict

    from langgraph.graph import add_messages

    _PlanExecuteState = TypedDict("_PlanExecuteState", {
        "messages": Annotated[list, add_messages],
        "client_tools": list[dict],
        "internal_tool_names": set[str],
        "iteration": int,
        "plan": list[PlanStep],
        "current_step_index": int,
        "task_message_count": int,
        "step_start_message_index": int,
        "plan_revisions": int,
    })

    _plan_execute_state_schema._cached = _PlanExecuteState  # type: ignore[attr-defined]
    return _PlanExecuteState


def _reflexion_state_schema() -> type:
    """State schema for the reflexion topology.

    Adds ``reflection_count`` (how many executor→critic round trips have
    completed) and ``last_verdict`` (one of ``"pass"``, ``"fail"``, or
    ``"max_reached"``) so the edge out of the critic can route without
    re-parsing the critic's JSON output.

    Uses the functional ``TypedDict`` syntax for the same reason as
    :func:`_state_schema` — see that function's docstring for details.
    """
    if hasattr(_reflexion_state_schema, "_cached"):
        return _reflexion_state_schema._cached  # type: ignore[attr-defined]

    from typing import TypedDict

    from langgraph.graph import add_messages

    _ReflexionState = TypedDict("_ReflexionState", {
        "messages": Annotated[list, add_messages],
        "client_tools": list[dict],
        "internal_tool_names": set[str],
        "iteration": int,
        "reflection_count": int,
        "last_verdict": str,
    })

    _reflexion_state_schema._cached = _ReflexionState  # type: ignore[attr-defined]
    return _ReflexionState


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _parse_structured_verdict(text: str) -> dict[str, Any]:
    """Parse a reviewer/critic LLM response into a structured verdict.

    The expected schema is ``{"status": "pass" | "fail", "issues":
    list[str], "patch": str | None}``.  Lenient parsing:

    * Tries a direct ``json.loads`` on the stripped content.
    * Falls back to extracting the first ``{...}`` block via regex if the
      model wrapped the JSON in prose or code fences.
    * Returns a conservative ``"pass"`` verdict on any parse failure so
      a malformed review never silently clobbers a correct executor
      answer.  This is a deliberate fail-safe: if the reviewer cannot
      express a crisp objection, we trust the executor.
    """
    fallback = {"status": "pass", "issues": [], "patch": None}
    if not text:
        return fallback

    try:
        parsed = json.loads(text.strip())
    except (ValueError, TypeError):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return fallback
        try:
            parsed = json.loads(match.group(0))
        except (ValueError, TypeError):
            return fallback

    if not isinstance(parsed, dict):
        return fallback

    status = parsed.get("status", "pass")
    if status not in ("pass", "fail"):
        status = "pass"
    issues = parsed.get("issues", [])
    if not isinstance(issues, list):
        issues = []
    patch = parsed.get("patch")
    if patch is not None and not isinstance(patch, str):
        patch = None
    return {"status": status, "issues": issues, "patch": patch}


def _parse_structured_plan(text: str) -> list[PlanStep]:
    """Parse a planner LLM response into a ``list[PlanStep]``.

    The expected schema is
    ``{"steps": [<str> | {"description": <str>, ...}, ...]}``.

    Accepts either plain strings in the ``steps`` array (treated as
    step descriptions) or objects with a ``description`` field.

    Lenient parsing with the same pattern as
    :func:`_parse_structured_verdict`: try direct ``json.loads``, fall
    back to a regex ``{...}`` extraction for models that wrap JSON in
    prose or code fences, and return an **empty list** on any failure.

    Returning empty rather than raising is the fail-safe: the plan
    router short-circuits to ``END`` on an empty plan, letting the
    planner's own (unparseable) response become the final reply to
    the user — far better than a 500 error or a nonsense plan.
    """
    fallback: list[PlanStep] = []
    if not text:
        return fallback

    try:
        parsed = json.loads(text.strip())
    except (ValueError, TypeError):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return fallback
        try:
            parsed = json.loads(match.group(0))
        except (ValueError, TypeError):
            return fallback

    if not isinstance(parsed, dict):
        return fallback

    steps_data = parsed.get("steps", [])
    if not isinstance(steps_data, list):
        return fallback

    steps: list[PlanStep] = []
    for item in steps_data:
        if isinstance(item, str):
            desc = item.strip()
            if desc:
                steps.append(PlanStep(description=desc))
        elif isinstance(item, dict):
            desc_raw = item.get("description", "")
            if isinstance(desc_raw, str):
                desc = desc_raw.strip()
                if desc:
                    steps.append(PlanStep(description=desc))
    return steps


def _parse_executor_verdict(text: str) -> dict[str, Any]:
    """Parse an executor LLM response into a structured step verdict.

    The expected schema is ``{"status": "complete" | "replan_needed"
    | "done_early", "answer": str, "reason": str}``.

    Lenient parsing:

    * Tries direct ``json.loads``, then regex fallback.
    * On any parse failure treats the input as ``status == "complete"``
      with ``answer`` set to the raw text.  This means a model that
      "forgets" to emit JSON and writes a plain final answer still
      completes the step gracefully — the replan/early-exit paths are
      only available to models that produce valid JSON, but the core
      pipeline never breaks.

    Unknown ``status`` values are coerced to ``"complete"`` (fail-safe).
    """
    raw = text or ""
    fallback = {"status": "complete", "answer": raw, "reason": ""}

    if not raw.strip():
        return fallback

    try:
        parsed = json.loads(raw.strip())
    except (ValueError, TypeError):
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return fallback
        try:
            parsed = json.loads(match.group(0))
        except (ValueError, TypeError):
            return fallback

    if not isinstance(parsed, dict):
        return fallback

    status = parsed.get("status", "complete")
    if status not in ("complete", "replan_needed", "done_early"):
        status = "complete"

    answer = parsed.get("answer", "")
    if not isinstance(answer, str):
        answer = str(answer)

    reason = parsed.get("reason", "")
    if not isinstance(reason, str):
        reason = str(reason)

    return {"status": status, "answer": answer, "reason": reason}

def _make_llm(
    node_cfg: LangGraphNodeConfig,
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
) -> Any:
    """Create a ``ChatOpenAI`` instance from a node config."""
    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {"model": node_cfg.model_id}
    api_key = node_cfg.api_key or config.api_key
    base_url = node_cfg.base_url or config.base_url
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    if node_cfg.max_output_tokens:
        kwargs["max_tokens"] = node_cfg.max_output_tokens
    if node_cfg.reasoning_effort:
        kwargs["model_kwargs"] = {"reasoning_effort": node_cfg.reasoning_effort}
    return ChatOpenAI(**kwargs)


def _prepend_system(
    state_messages: list[Any],
    instructions: str | None,
) -> list[Any]:
    """Return ``state_messages`` with a ``SystemMessage`` prepended.

    If ``instructions`` is falsy the input is returned unchanged.  The
    input list is never mutated — callers pass the returned list to
    ``llm.invoke`` without touching graph state, so the shared
    ``messages`` field (which uses the ``add_messages`` reducer) isn't
    polluted with per-node system prompts.
    """
    if not instructions:
        return state_messages
    from langchain_core.messages import SystemMessage
    return [SystemMessage(content=instructions), *state_messages]


def _resolve_instructions(
    node_cfg: LangGraphNodeConfig,
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
) -> str | None:
    """Pick the system prompt for a node.

    Node-specific ``instructions`` take precedence (used by specialised
    roles such as ``reviewer`` and ``planner``).  If unset, fall back
    to the strategy-level ``orchestrator_instructions`` so the generic
    executor still gets its persona.
    """
    return node_cfg.instructions or config.orchestrator_instructions


def _make_tool_handler(internal_tools: list[Any]) -> Callable[[dict], dict]:
    """Return a tool_handler node function.

    Classifies tool calls as internal (in ``internal_tools``) or external
    (client-provided).  Executes internal tools inline; calls
    ``interrupt()`` for external tools so the client can execute them.

    .. important::
       This node intentionally **does not** bump ``state["iteration"]``.
       Only LLM-backed nodes (executor / reviewer / planner / critic)
       increment it, so ``iteration`` counts LLM invocations rather than
       graph steps.  A tool-heavy turn that triggers many rounds of
       internal tool execution therefore stays within the semantic
       budget set by ``max_iterations``.  The framework-level
       ``recursion_limit`` still bounds total super-steps — see
       ``NemoSwitchyardLangGraphOrchestratorStrategy._build_graph_config``.
    """
    def tool_handler(state: dict) -> dict:
        from langgraph.types import interrupt

        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        internal_tool_map = {t.name: t for t in internal_tools}

        internal_results: list[Any] = []
        actual_internal: list[dict] = []
        actual_external: list[dict] = []
        for tc in tool_calls:
            if tc.get("name", "") in internal_tool_map:
                actual_internal.append(tc)
            else:
                actual_external.append(tc)

        from langchain_core.messages import ToolMessage
        for tc in actual_internal:
            try:
                tool = internal_tool_map[tc["name"]]
                result = tool.invoke(tc.get("args", {}))
                internal_results.append(ToolMessage(
                    content=str(result), tool_call_id=tc["id"],
                ))
            except Exception as exc:
                internal_results.append(ToolMessage(
                    content=f"Error: {exc}", tool_call_id=tc["id"],
                ))

        if actual_external:
            interrupt({
                "tool_calls": actual_external,
                "pending_internal_results": [
                    {"content": m.content, "tool_call_id": m.tool_call_id}
                    for m in internal_results
                ],
            })

        # Deliberately no "iteration" key in this update — tool execution
        # is "free" as far as the semantic budget is concerned.
        return {"messages": internal_results}

    return tool_handler


def _make_route_after_executor(max_iterations: int) -> Callable[[dict], str]:
    """Build the conditional-edge routing function for the executor node.

    This is **not an agent or an LLM call** — it is a pure-Python
    predicate that LangGraph invokes on the edge out of ``executor`` to
    pick the next destination:

    * ``iteration >= max_iterations`` → ``END`` (runaway guard).
    * Last message has ``tool_calls`` → ``"tool_handler"``.
    * Otherwise → ``END`` (LLM returned plain content, conversation done).
    """
    def route_after_executor(state: dict) -> str:
        from langgraph.graph import END

        if state["iteration"] >= max_iterations:
            return END
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return END
        return "tool_handler"

    return route_after_executor


def _get_node_config(
    name: str,
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
) -> LangGraphNodeConfig:
    """Look up a node by name, falling back to the first node."""
    by_name = {n.name: n for n in config.nodes}
    cfg = by_name.get(name)
    if cfg:
        return cfg
    if config.nodes:
        return config.nodes[0]
    raise ValueError(f"Node {name!r} not found and config.nodes is empty")


def _compile(graph: Any, checkpointer: Any) -> Any:
    """Compile a StateGraph with an optional checkpointer."""
    kwargs: dict[str, Any] = {}
    if checkpointer is not None:
        kwargs["checkpointer"] = checkpointer
    return graph.compile(**kwargs)


# ---------------------------------------------------------------------------
# Topology: executor (default)
#
#   executor ──[route_after_executor]──┬─→ tool_handler → executor  (loop)
#                                      └─→ END                      (done)
# ---------------------------------------------------------------------------

def _build_executor_graph(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    internal_tools: list[Any] | None,
    checkpointer: Any,
) -> Any:
    from langgraph.graph import END, StateGraph

    executor_cfg = _get_node_config("executor", config)
    executor_llm = _make_llm(executor_cfg, config)
    executor_instr = _resolve_instructions(executor_cfg, config)
    all_tools = list(internal_tools or [])

    graph = StateGraph(_state_schema())

    def executor_node(state: dict) -> dict:
        bind_schemas = all_tools + state.get("client_tools", [])
        llm = executor_llm.bind_tools(bind_schemas) if bind_schemas else executor_llm
        response = llm.invoke(_prepend_system(state["messages"], executor_instr))
        return {"messages": [response], "iteration": state["iteration"] + 1}

    graph.add_node("executor", executor_node)
    graph.add_node("tool_handler", _make_tool_handler(all_tools))

    route_after_executor = _make_route_after_executor(config.max_iterations)
    graph.set_entry_point("executor")
    graph.add_conditional_edges("executor", route_after_executor, {
        "tool_handler": "tool_handler", END: END,
    })
    graph.add_edge("tool_handler", "executor")

    return _compile(graph, checkpointer)


# ---------------------------------------------------------------------------
# Topology: evaluator
#
#   executor ──[route_after_executor]──┬─→ tool_handler → executor  (loop)
#                                      ├─→ reviewer → END
#                                      └─→ END          (iter ≥ max)
#
# On ``iteration >= max_iterations`` we route to END rather than the
# reviewer — the reviewer cannot usefully "fix" a conversation that hasn't
# finished, and feeding it mid-loop state tends to synthesize a bogus
# final answer.  This matches the runaway-guard behavior of the executor
# topology.
#
# The reviewer emits a structured ``{status, issues, patch}`` JSON
# verdict; the node parses it and emits a final ``AIMessage`` whose
# content is either the executor's original answer (``status == "pass"``
# or parse failure — the fail-safe path) or ``patch``
# (``status == "fail"`` with a non-empty ``patch``).  This means a
# malformed or indecisive review can never silently regress a correct
# answer.
# ---------------------------------------------------------------------------

def _build_evaluator_graph(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    internal_tools: list[Any] | None,
    checkpointer: Any,
) -> Any:
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, StateGraph

    executor_cfg = _get_node_config("executor", config)
    reviewer_cfg = _get_node_config("reviewer", config)
    executor_llm = _make_llm(executor_cfg, config)
    reviewer_llm = _make_llm(reviewer_cfg, config)
    executor_instr = _resolve_instructions(executor_cfg, config)
    reviewer_instr = _resolve_instructions(reviewer_cfg, config)
    all_tools = list(internal_tools or [])

    graph = StateGraph(_state_schema())

    def executor_node(state: dict) -> dict:
        bind_schemas = all_tools + state.get("client_tools", [])
        llm = executor_llm.bind_tools(bind_schemas) if bind_schemas else executor_llm
        response = llm.invoke(_prepend_system(state["messages"], executor_instr))
        return {"messages": [response], "iteration": state["iteration"] + 1}

    def reviewer_node(state: dict) -> dict:
        executor_answer = ""
        last = state["messages"][-1] if state["messages"] else None
        if last is not None:
            executor_answer = getattr(last, "content", "") or ""

        response = reviewer_llm.invoke(_prepend_system(state["messages"], reviewer_instr))
        verdict_text = getattr(response, "content", "") or ""
        verdict = _parse_structured_verdict(verdict_text)

        if verdict["status"] == "fail" and verdict["patch"]:
            final_content = verdict["patch"]
        else:
            final_content = executor_answer

        return {
            "messages": [AIMessage(content=final_content)],
            "iteration": state["iteration"] + 1,
        }

    graph.add_node("executor", executor_node)
    graph.add_node("tool_handler", _make_tool_handler(all_tools))
    graph.add_node("reviewer", reviewer_node)

    max_iterations = config.max_iterations

    def route_after_executor(state: dict) -> str:
        if state["iteration"] >= max_iterations:
            return END
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tool_handler"
        return "reviewer"

    graph.set_entry_point("executor")
    graph.add_conditional_edges("executor", route_after_executor, {
        "tool_handler": "tool_handler",
        "reviewer": "reviewer",
        END: END,
    })
    graph.add_edge("tool_handler", "executor")
    graph.add_edge("reviewer", END)

    return _compile(graph, checkpointer)


# ---------------------------------------------------------------------------
# Topology: plan_execute (classical plan-once / execute-each-step, with
# adaptive replan, structured completion, and O(N) executor context)
#
#   START → planner ──[route_after_planner]──┬─→ END       (empty plan:
#                                            │              planner message
#                                            │              is the reply)
#                                            │
#                                            └─→ step_setup → executor
#                                                    ▲           │
#                                                    │    route_after_executor
#                                                    │           │
#                                                    │  ┌────────┼─────────┬────────────┐
#                                                    │  │        │         │            │
#                                                    │  tool_    complete  replan_      done_
#                                                    │  calls              needed       early
#                                                    │  │        │         │            │
#                                                    │  ▼        ▼         ▼            ▼
#                                                    │ tool_   step_done  planner      END
#                                                    │ handler             │
#                                                    │  │        │         ▼
#                                                    │  └→ exec  │        (revised plan;
#                                                    │           │         new steps appended)
#                                                    │    route_after_step_done
#                                                    │           │
#                                                    └── more ───┤
#                                                                │
#                                                           all done
#                                                                ▼
#                                                               END
#
# Key invariants (the things that make this honest about its name):
#
# 1. **Planner emits strict state**: its LLM response is parsed as
#    JSON ``{"steps": [...]}`` into a typed ``list[PlanStep]``.  Every
#    downstream node reads ``state["plan"]`` directly — the executor
#    never re-parses the planner's message to figure out what to do.
#
# 2. **Executor context is compact** (O(N) over N steps, not O(N²)).
#    ``executor_node`` builds its LLM input from:
#      * the user's original messages (``messages[:task_message_count]``)
#      * a scratchpad summary of completed steps (from ``state.plan``)
#      * the current step's messages only
#        (``messages[step_start_message_index:]``)
#    The full history is still retained in state for audit, but is not
#    fed to the LLM.
#
# 3. **Executor emits structured completion**: each final message is
#    expected as ``{"status": "complete" | "replan_needed" |
#    "done_early", "answer": ..., "reason": ...}``.  Plain text is
#    gracefully accepted as ``status == "complete"``.
#
# 4. **Adaptive replan**: when the executor emits ``replan_needed``,
#    control routes back to ``planner`` (bounded by
#    ``config.max_plan_revisions``).  Completed steps stay at the front
#    of ``plan``; the planner appends new steps for the remaining work.
#
# 5. **Tool calls don't advance the step**: ``tool_handler`` loops back
#    to the same executor; only a non-tool executor response advances.
#
# 6. **Graceful error handling**: both LLM nodes wrap ``invoke`` in a
#    try/except and emit an error ``AIMessage`` so the graph degrades
#    instead of raising.
# ---------------------------------------------------------------------------

def _build_plan_execute_graph(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    internal_tools: list[Any] | None,
    checkpointer: Any,
) -> Any:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph import END, StateGraph

    planner_cfg = _get_node_config("planner", config)
    executor_cfg = _get_node_config("executor", config)
    planner_llm = _make_llm(planner_cfg, config)
    executor_llm = _make_llm(executor_cfg, config)
    planner_instr = _resolve_instructions(planner_cfg, config)
    executor_instr = _resolve_instructions(executor_cfg, config)
    all_tools = list(internal_tools or [])
    max_iterations = config.max_iterations
    max_plan_revisions = config.max_plan_revisions

    graph = StateGraph(_plan_execute_state_schema())

    # ------------------------------------------------------------------
    # Prompt builders (kept as closures so tests can inspect them via
    # the captured LLM invocations, and so a future optimisation can
    # compose them without ripping apart node bodies)
    # ------------------------------------------------------------------

    def _build_planner_system(state: dict) -> str:
        """Compose the planner's system prompt.

        On the initial call, just asks for a JSON plan.  On replan,
        prepends a scratchpad of completed steps and asks for the
        REMAINING work only.
        """
        parts: list[str] = []
        if planner_instr:
            parts.append(planner_instr)

        completed = [s for s in state.get("plan", []) if s.completed]
        if completed:
            scratchpad = "\n".join(
                f"  [Step {i + 1}] {s.description}\n    Result: {s.result}"
                for i, s in enumerate(completed)
            )
            parts.append(
                "The following steps have already been completed:\n"
                f"{scratchpad}\n\n"
                "Emit a plan for the REMAINING work only. If the task is "
                'already complete, emit {"steps": []}.'
            )

        parts.append(
            "Output ONLY a JSON object (no prose, no code fences) with "
            "this exact schema:\n"
            '  {"steps": ["<step 1 description>", "<step 2 description>", ...]}\n'
            "Each step should be self-contained and actionable."
        )
        return "\n\n".join(parts)

    def _build_step_prompt(idx: int, total: int, description: str) -> str:
        """Prompt injected into the conversation by step_setup."""
        return (
            f"Step {idx + 1}/{total}: {description}\n\n"
            "Focus on this step only.  Use tools as needed.  When you "
            "have a final answer for this step, respond with a JSON "
            "object (and nothing else) matching exactly one of:\n"
            '  {"status": "complete",       "answer": "<your answer for this step>"}\n'
            '  {"status": "replan_needed",  "reason": "<why the remaining plan needs revision>"}\n'
            '  {"status": "done_early",     "answer": "<the final answer for the overall task>"}\n'
        )

    def _build_executor_context(state: dict) -> list[Any]:
        """Compose the compact message list the executor LLM actually sees.

        Shape: [original-task messages] + [scratchpad] + [current-step messages].
        This is O(original-task-size) + O(completed-steps) + O(current-step-chatter),
        independent of prior steps' chatter.
        """
        task_end = state.get("task_message_count") or 0
        step_start = state.get(
            "step_start_message_index", len(state["messages"])
        )
        messages: list[Any] = list(state["messages"][:task_end])

        completed = [
            s for s in state["plan"][: state["current_step_index"]] if s.completed
        ]
        if completed:
            scratchpad_lines = [
                f"- Completed step {i + 1}: {s.description}\n  Result: {s.result}"
                for i, s in enumerate(completed)
            ]
            messages.append(HumanMessage(content=(
                "Context from prior completed steps:\n"
                + "\n".join(scratchpad_lines)
            )))

        messages.extend(state["messages"][step_start:])
        return messages

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def planner_node(state: dict) -> dict:
        """Initial plan OR replan.  Emits JSON ``{"steps": [...]}``."""
        system_prompt = _build_planner_system(state)

        try:
            response = planner_llm.invoke(
                _prepend_system(state["messages"], system_prompt),
            )
        except Exception as exc:
            logger.exception("Planner LLM invocation failed")
            return {
                "messages": [AIMessage(
                    content=f"Planner error: {exc}. No plan produced.",
                )],
                "plan": list(state.get("plan", [])),
                "iteration": state["iteration"] + 1,
            }

        plan_text = getattr(response, "content", "") or ""
        new_steps = _parse_structured_plan(plan_text)

        prior_plan = list(state.get("plan", []))
        prior_index = state.get("current_step_index", 0)
        # A replan is any call where the planner has already run once —
        # i.e. ``state.plan`` already holds steps from a prior invocation.
        # This is the one signal that works regardless of whether
        # ``current_step_index`` has advanced yet (a replan triggered
        # *during* step 1 has ``current_step_index == 0``).
        is_replan = len(prior_plan) > 0
        completed = prior_plan[:prior_index]
        new_plan = completed + new_steps

        task_message_count = state.get("task_message_count")
        if task_message_count is None:
            task_message_count = len(state["messages"])

        update: dict[str, Any] = {
            "messages": [response],
            "plan": new_plan,
            "current_step_index": prior_index,
            "task_message_count": task_message_count,
            "iteration": state["iteration"] + 1,
        }
        if is_replan:
            update["plan_revisions"] = state.get("plan_revisions", 0) + 1
        return update

    def step_setup_node(state: dict) -> dict:
        """Inject a HumanMessage naming the current step and mark the step boundary."""
        idx = state["current_step_index"]
        total = len(state["plan"])
        step = state["plan"][idx]
        return {
            "messages": [HumanMessage(
                content=_build_step_prompt(idx, total, step.description),
            )],
            "step_start_message_index": len(state["messages"]),
        }

    def executor_node(state: dict) -> dict:
        """Invoke the executor with a compact per-step context."""
        bind_schemas = all_tools + state.get("client_tools", [])
        llm = executor_llm.bind_tools(bind_schemas) if bind_schemas else executor_llm
        context = _build_executor_context(state)

        try:
            response = llm.invoke(_prepend_system(context, executor_instr))
        except Exception as exc:
            logger.exception("Executor LLM invocation failed")
            response = AIMessage(
                content=json.dumps({
                    "status": "complete",
                    "answer": f"Executor error: {exc}",
                    "reason": "",
                }),
            )
        return {"messages": [response], "iteration": state["iteration"] + 1}

    def step_done_node(state: dict) -> dict:
        """Record the executor's verdict, append a clean answer, advance.

        Reads the last assistant message, parses the structured verdict,
        stores the ``answer`` field in ``plan[idx].result``, and
        appends a plain ``AIMessage`` so ``messages[-1].content`` is
        always the human-readable answer (not the raw JSON).
        """
        idx = state["current_step_index"]
        plan = list(state["plan"])
        last = state["messages"][-1] if state["messages"] else None
        raw = getattr(last, "content", "") or ""
        verdict = _parse_executor_verdict(raw)

        answer = verdict["answer"] or raw
        plan[idx] = replace(plan[idx], completed=True, result=answer)
        return {
            "messages": [AIMessage(content=answer)],
            "plan": plan,
            "current_step_index": idx + 1,
        }

    graph.add_node("planner", planner_node)
    graph.add_node("step_setup", step_setup_node)
    graph.add_node("executor", executor_node)
    graph.add_node("tool_handler", _make_tool_handler(all_tools))
    graph.add_node("step_done", step_done_node)

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route_after_planner(state: dict) -> str:
        """Empty plan / all steps already complete → END.  Otherwise → step_setup."""
        plan = state.get("plan", [])
        if not plan:
            return END
        if state.get("current_step_index", 0) >= len(plan):
            return END
        return "step_setup"

    def route_after_executor(state: dict) -> str:
        """Tool-loop, step_done, replan, or done_early — based on last message."""
        if state["iteration"] >= max_iterations:
            return END
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tool_handler"

        raw = getattr(last, "content", "") or ""
        verdict = _parse_executor_verdict(raw)

        if verdict["status"] == "done_early":
            return "step_done"  # capture the answer and then route to END
        if verdict["status"] == "replan_needed":
            if state.get("plan_revisions", 0) >= max_plan_revisions:
                return "step_done"
            return "planner"
        return "step_done"

    def route_after_step_done(state: dict) -> str:
        """Advance to next step, or END when the plan is exhausted.

        Also handles the ``done_early`` path: if the last executor
        verdict was ``done_early`` we end now rather than continuing
        to the next step.  We read the verdict from the PRE-clean
        message, which ``step_done`` preserves in ``messages[-2]`` (the
        clean AIMessage it appended is at ``messages[-1]``).
        """
        if state["iteration"] >= max_iterations:
            return END
        # done_early override
        msgs = state["messages"]
        if len(msgs) >= 2:
            pre_clean = msgs[-2]
            raw = getattr(pre_clean, "content", "") or ""
            verdict = _parse_executor_verdict(raw)
            if verdict["status"] == "done_early":
                return END

        if state["current_step_index"] >= len(state["plan"]):
            return END
        return "step_setup"

    graph.set_entry_point("planner")
    graph.add_conditional_edges("planner", route_after_planner, {
        "step_setup": "step_setup",
        END: END,
    })
    graph.add_edge("step_setup", "executor")
    graph.add_conditional_edges("executor", route_after_executor, {
        "tool_handler": "tool_handler",
        "step_done": "step_done",
        "planner": "planner",
        END: END,
    })
    graph.add_edge("tool_handler", "executor")
    graph.add_conditional_edges("step_done", route_after_step_done, {
        "step_setup": "step_setup",
        END: END,
    })

    return _compile(graph, checkpointer)


# ---------------------------------------------------------------------------
# Topology: reflexion
#
#   executor ──[route_after_executor]──┬─→ tool_handler → executor
#                                      └─→ critic ──[route_after_critic]──┐
#                                                                         │
#      ┌───────────────── executor (retry with critique) ←──── "fail" ────┤
#      │                                                                  │
#      └── END  ←──────────── "pass" or reflection_count ≥ max_reflections┘
#
# Unlike the evaluator topology, the critic never produces the user-
# facing answer: it emits only a structured verdict.  When the verdict
# is ``"fail"`` and we have reflections remaining, the critic appends
# a ``HumanMessage`` containing the critique and routes back to the
# executor, which retries with tool access and the full conversation
# history.  This lets the *executor* fix its own answer (Reflexion
# pattern) rather than asking an un-grounded reviewer to rewrite it.
# ---------------------------------------------------------------------------

def _build_reflexion_graph(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    internal_tools: list[Any] | None,
    checkpointer: Any,
) -> Any:
    from langchain_core.messages import HumanMessage
    from langgraph.graph import END, StateGraph

    executor_cfg = _get_node_config("executor", config)
    critic_cfg = _get_node_config("critic", config)
    executor_llm = _make_llm(executor_cfg, config)
    critic_llm = _make_llm(critic_cfg, config)
    executor_instr = _resolve_instructions(executor_cfg, config)
    critic_instr = _resolve_instructions(critic_cfg, config)
    all_tools = list(internal_tools or [])
    max_iterations = config.max_iterations
    max_reflections = config.max_reflections

    graph = StateGraph(_reflexion_state_schema())

    def executor_node(state: dict) -> dict:
        bind_schemas = all_tools + state.get("client_tools", [])
        llm = executor_llm.bind_tools(bind_schemas) if bind_schemas else executor_llm
        response = llm.invoke(_prepend_system(state["messages"], executor_instr))
        return {"messages": [response], "iteration": state["iteration"] + 1}

    def critic_node(state: dict) -> dict:
        response = critic_llm.invoke(_prepend_system(state["messages"], critic_instr))
        verdict = _parse_structured_verdict(getattr(response, "content", "") or "")
        reflections = state.get("reflection_count", 0)

        update: dict[str, Any] = {"iteration": state["iteration"] + 1}

        if verdict["status"] == "pass":
            update["last_verdict"] = "pass"
            return update

        if reflections >= max_reflections:
            update["last_verdict"] = "max_reached"
            return update

        critique = verdict["patch"] or "; ".join(verdict["issues"]) or (
            "Please revise your previous answer."
        )
        feedback = (
            f"Reviewer feedback: {critique}\n\n"
            "Please revise your previous answer, keeping it correct and "
            "fixing the issues above."
        )
        update["messages"] = [HumanMessage(content=feedback)]
        update["reflection_count"] = reflections + 1
        update["last_verdict"] = "fail"
        return update

    graph.add_node("executor", executor_node)
    graph.add_node("tool_handler", _make_tool_handler(all_tools))
    graph.add_node("critic", critic_node)

    def route_after_executor(state: dict) -> str:
        if state["iteration"] >= max_iterations:
            return END
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tool_handler"
        return "critic"

    def route_after_critic(state: dict) -> str:
        if state["iteration"] >= max_iterations:
            return END
        if state.get("last_verdict") == "fail":
            return "executor"
        return END

    graph.set_entry_point("executor")
    graph.add_conditional_edges("executor", route_after_executor, {
        "tool_handler": "tool_handler",
        "critic": "critic",
        END: END,
    })
    graph.add_edge("tool_handler", "executor")
    graph.add_conditional_edges("critic", route_after_critic, {
        "executor": "executor",
        END: END,
    })

    return _compile(graph, checkpointer)


# ---------------------------------------------------------------------------
# GraphBuilder dispatcher
# ---------------------------------------------------------------------------

_BuilderFn = Callable[
    [NemoSwitchyardLangGraphOrchestratorStrategyConfig, list[Any] | None, Any],
    Any,
]


class GraphBuilder:
    """Dispatches ``config.graph_type`` to the right topology builder.

    Usage::

        graph = GraphBuilder.build(config, internal_tools, checkpointer)
    """

    _BUILDERS: dict[str, _BuilderFn] = {
        "executor": _build_executor_graph,
        "evaluator": _build_evaluator_graph,
        "plan_execute": _build_plan_execute_graph,
        "reflexion": _build_reflexion_graph,
    }

    GRAPH_TYPES: list[str] = list(_BUILDERS)

    @classmethod
    def build(
        cls,
        config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        internal_tools: list[Any] | None = None,
        checkpointer: Any = None,
    ) -> Any:
        """Build and compile a graph for ``config.graph_type``."""
        builder = cls._BUILDERS.get(config.graph_type)
        if not builder:
            raise ValueError(
                f"Unknown graph_type {config.graph_type!r}. "
                f"Available: {cls.GRAPH_TYPES}"
            )
        if not config.nodes:
            raise ValueError(
                "At least one node (executor) is required in config.nodes"
            )
        return builder(config, internal_tools, checkpointer)


# ---------------------------------------------------------------------------
# Checkpointer factory
# ---------------------------------------------------------------------------

def build_checkpointer(config: NemoSwitchyardLangGraphOrchestratorStrategyConfig) -> Any:
    """Instantiate the checkpointer from config."""
    cfg = config.checkpointer
    if cfg.backend == "memory":
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()
    if cfg.backend == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver
        return SqliteSaver.from_conn_string(cfg.connection_string or ":memory:")
    if cfg.backend == "postgres":
        from langgraph.checkpoint.postgres import PostgresSaver
        return PostgresSaver.from_conn_string(cfg.connection_string or "")
    raise ValueError(f"Unknown checkpointer backend: {cfg.backend!r}")


# ---------------------------------------------------------------------------
# MCP lifecycle
# ---------------------------------------------------------------------------

async def connect_mcp(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
) -> tuple[Any, list[Any], set[str]]:
    """Start MCP servers and load tools as LangChain BaseTool objects.

    Returns ``(mcp_client, tools, internal_tool_names)``.
    """
    if not config.mcp_servers:
        return None, [], set()

    from langchain_mcp_adapters.client import MultiServerMCPClient

    server_configs: dict[str, dict[str, Any]] = {}
    for spec in config.mcp_servers:
        entry: dict[str, Any] = {"transport": spec.transport}
        if spec.transport == "stdio":
            if spec.command:
                entry["command"] = spec.command
            entry["args"] = spec.args
            if spec.env:
                entry["env"] = spec.env
        else:
            if spec.url:
                entry["url"] = spec.url
            if spec.headers:
                entry["headers"] = spec.headers
        server_configs[spec.name] = entry

    client = MultiServerMCPClient(server_configs)
    await client.__aenter__()
    tools = client.get_tools()

    filtered_tools = []
    for spec in config.mcp_servers:
        if spec.tool_filter is not None:
            allowed = set(spec.tool_filter)
            filtered_tools.extend(t for t in tools if t.name in allowed)
        else:
            server_tool_names = {t.name for t in tools}
            filtered_tools.extend(t for t in tools if t.name in server_tool_names)

    if not any(s.tool_filter for s in config.mcp_servers):
        filtered_tools = tools

    internal_names = {t.name for t in filtered_tools}
    return client, filtered_tools, internal_names
