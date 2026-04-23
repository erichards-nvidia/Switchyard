"""Shared helpers for LangGraph orchestrator integration tests.

These helpers live outside ``conftest.py`` because they pull in the
optional ``langgraph`` dependency.  Importing them is guarded by
``skip_if_no_langgraph``; tests that use LangGraph features simply
decorate their classes or modules with it.

Exports:
    - ``_HAS_LANGGRAPH``           (module-level flag)
    - ``skip_if_no_langgraph``     (pytest skip marker)
    - ``make_langgraph_backend``   (build a V2 backend for direct call() tests)
    - ``start_langgraph_orchestrator_server`` (launch an HTTP server subprocess)
    - ``run_external_tool_loop``   (drive interrupt/resume rounds at the backend layer)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest

from tests.offline_production_tests.conftest import (
    REPO_ROOT,
    get_nvidia_config,
)

logger = logging.getLogger("offline_tests.langgraph_helpers")

try:
    import langgraph  # noqa: F401
    _HAS_LANGGRAPH = True
except ImportError:
    _HAS_LANGGRAPH = False

skip_if_no_langgraph = pytest.mark.skipif(
    not _HAS_LANGGRAPH,
    reason="langgraph extras not installed (install with `uv sync --extra langgraph`)",
)


# ---------------------------------------------------------------------------
# Strategy factory
# ---------------------------------------------------------------------------


def make_langgraph_backend(
    *,
    preset: str | None = None,
    config: Any = None,
    executor_model: str | None = None,
    graph_type: str = "executor",
    mcp_servers: list | None = None,
    max_iterations: int = 25,
    extra_nodes: list | None = None,
):
    """Build a :class:`LangGraphOrchestratorLLMBackend` for tests.

    Three construction modes, checked in order:

    1. ``config`` — pass a pre-built config directly.
    2. ``preset`` — a named preset (``single_agent``, ``coder``,
       ``evaluator_optimizer``, ``plan_execution``).  Connectivity is
       filled in from ``get_nvidia_config()``.
    3. Individual params — ``executor_model`` defaults to the NVIDIA
       model, and the graph is built with the provided topology.

    Args:
        preset: Named LangGraphRecipeFactory preset.
        config: Pre-built ``LangGraphOrchestratorBackendConfig``.
        executor_model: Override for the executor node's model id.
        graph_type: Graph topology when not using a preset.
        mcp_servers: MCP servers to attach.
        max_iterations: Graph step limit.
        extra_nodes: Extra ``LangGraphNodeConfig`` objects for multi-node
            topologies (e.g. ``reviewer``, ``planner``).
    """
    from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
        LangGraphOrchestratorLLMBackend,
    )
    from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
        LangGraphNodeConfig,
        LangGraphOrchestratorBackendConfig,
    )
    from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
        LangGraphRecipeFactory,
    )

    nvidia = get_nvidia_config()

    if config is not None:
        lg_config = config
    elif preset is not None:
        factory_method = LangGraphRecipeFactory.get(preset)
        kwargs: dict[str, Any] = {
            "api_key": nvidia["api_key"],
            "api_base": nvidia["base_url"],
            "max_iterations": max_iterations,
        }
        if executor_model is not None:
            kwargs["executor_model"] = executor_model
        if mcp_servers:
            kwargs["mcp_servers"] = mcp_servers
        lg_config = factory_method(**kwargs)
    else:
        nodes = [
            LangGraphNodeConfig(
                name="executor",
                model_id=executor_model or nvidia["model"],
            ),
        ]
        if extra_nodes:
            nodes.extend(extra_nodes)
        lg_config = LangGraphOrchestratorBackendConfig(
            graph_type=graph_type,
            nodes=nodes,
            mcp_servers=mcp_servers or [],
            max_iterations=max_iterations,
            api_key=nvidia["api_key"],
            base_url=nvidia["base_url"],
        )

    return LangGraphOrchestratorLLMBackend(lg_config)


# ---------------------------------------------------------------------------
# Server subprocess
# ---------------------------------------------------------------------------


def start_langgraph_orchestrator_server(
    port: int,
    api_key: str,
    api_base: str,
    *,
    preset: str | None = None,
    orchestrator_model: str = "openai/openai/gpt-5.2",
    max_iterations: int = 25,
) -> subprocess.Popen:
    """Launch the unified server with ``orchestrator --engine langgraph``.

    Mirrors ``_start_orchestrator_server`` from ``test_orchestrator_e2e.py``
    but passes ``--engine langgraph`` so the LangGraph recipe is used.
    """
    cmd = [
        sys.executable, "-m", "nemo_switchyard.server.run_server",
        "orchestrator",
        "--engine", "langgraph",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--orchestrator-model", orchestrator_model,
        "--max-iterations", str(max_iterations),
        "--api-key", api_key,
        "--api-base", api_base,
    ]
    if preset:
        cmd.extend(["--preset", preset])

    logger.info(f"[LGOrchestratorServer] Starting: {' '.join(cmd)}")

    env = os.environ.copy()
    env.setdefault("OPENAI_API_KEY", api_key)

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        env=env,
    )


# ---------------------------------------------------------------------------
# External-tool interrupt/resume loop driver
# ---------------------------------------------------------------------------


async def run_external_tool_loop(
    backend,
    initial_request: dict,
    tool_handlers: dict[str, Callable[[dict], str]],
    max_turns: int = 6,
) -> dict:
    """Drive the LangGraph interrupt/resume loop at the backend layer.

    Analogous to ``SwitchyardDummyHarness.chat_with_tools`` but calls
    ``backend.call()`` directly instead of going through HTTP.  At each
    turn:

    1. Call ``backend.call(ctx, OpenAIChatRequest(...))`` with the
       current conversation.
    2. If the response has ``finish_reason="tool_calls"``, execute each
       tool call via ``tool_handlers`` and append the results.
    3. If the response has ``finish_reason="stop"``, return.

    Args:
        backend: A ``LangGraphOrchestratorLLMBackend``.
        initial_request: Chat Completions request dict (messages + tools).
        tool_handlers: Map of ``function_name -> handler(args_dict) -> str``.
        max_turns: Hard cap on round trips.

    Returns:
        Dict with ``content``, ``turns`` (list of per-turn dicts with
        ``finish_reason``/``tool_calls``/``tool_results``), ``messages``
        (full conversation), and ``final_response``.
    """
    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest

    conversation = list(initial_request.get("messages", []))
    tools = initial_request.get("tools", [])
    model = initial_request.get("model", "unknown")

    turns: list[dict] = []

    for turn_num in range(1, max_turns + 1):
        ctx = ProxyContext()
        request = {
            "model": model,
            "messages": list(conversation),
            "tools": tools,
        }
        response = await backend.call(ctx, OpenAIChatRequest(request))
        completion = response.body
        choice = completion.choices[0]
        finish_reason = choice.finish_reason
        tool_calls = choice.message.tool_calls or []

        logger.info(
            f"  [ToolLoop] Turn {turn_num}: finish_reason={finish_reason}, "
            f"tool_calls={len(tool_calls)}"
        )

        if finish_reason != "tool_calls":
            turns.append({
                "finish_reason": finish_reason,
                "content": choice.message.content,
                "tool_calls": None,
                "tool_results": None,
            })
            conversation.append({
                "role": "assistant",
                "content": choice.message.content or "",
            })
            return {
                "content": choice.message.content or "",
                "turns": turns,
                "messages": conversation,
                "final_response": completion,
            }

        conversation.append({
            "role": "assistant",
            "content": choice.message.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        })

        tool_results = []
        for tc in tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            handler = tool_handlers.get(name)
            if handler is None:
                raise ValueError(
                    f"No handler registered for tool {name!r}. "
                    f"Known handlers: {list(tool_handlers)}"
                )
            try:
                result = handler(args)
            except Exception as exc:
                result = json.dumps({"error": str(exc)})
            if not isinstance(result, str):
                result = json.dumps(result)
            conversation.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })
            tool_results.append({
                "tool_call_id": tc.id,
                "function_name": name,
                "arguments": args,
                "result": result,
            })

        turns.append({
            "finish_reason": "tool_calls",
            "content": choice.message.content,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
        })

    raise RuntimeError(
        f"External tool loop did not terminate within {max_turns} turns"
    )
