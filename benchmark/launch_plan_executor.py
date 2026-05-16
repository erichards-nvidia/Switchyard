# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-button launcher for the plan-executor router Switchyard.

Wraps :mod:`benchmark.run_plan_executor_server` with the TB-Lite
plan-executor tested config baked in so a colleague can start the same
Switchyard instance we benchmarked without remembering the full flag
list.  Sibling to :mod:`benchmark.launch_llm_classifier` — each
launcher owns its router's tested defaults and exposes only the knobs
that vary per run.

Flexible knobs:

* ``--mode`` (``planner`` / ``no-planner``)
* ``--executor-model`` / ``--planner-model``
* ``--port``

Everything else (executor format = ``anthropic`` for the default Opus
planner, ``openai`` for V4 Pro executor; base URL = NVIDIA Inference
Hub; API key env = ``NVIDIA_API_KEY``; 600s executor timeout, 120s
planner timeout; planner ``fail_open=True``, ``inject_plan=True``,
``disable_reasoning=True``, ``max_request_chars=16000``) is hardcoded
to the values used during TB-Lite validation.  If you need to deviate
from any of these, drop to :mod:`benchmark.run_plan_executor_server`
directly — it exposes the full surface.

Defaults reflect the **distillation** sweep configuration: Opus 4.7
planner + DeepSeek V4 Pro executor, where the hypothesis is "can a
frontier planner lift a cheap executor toward strong-model solve
rate?"  For the **cheap-planner control** configuration (V4 Pro plans,
Opus 4.7 executes — does cheap planning add value to a frontier
model?), flip both ``--planner-model`` and ``--executor-model``::

    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_plan_executor.py \\
        --planner-model nvidia/deepseek-ai/evals-deepseek-v4-pro \\
        --executor-model aws/anthropic/bedrock-claude-opus-4-7

Note that flipping models also flips the *backend format* convention
baked here — Opus on Bedrock needs ``anthropic`` format for adaptive
thinking, V4 Pro uses ``openai``.  Since this launcher pins one
backend format per executor model, the cheap-planner flip currently
needs the full-control entry point.  (See "Limitations" below.)

Usage::

    # Default distillation config (Opus plans, V4 Pro executes)
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_plan_executor.py

    # No-planner baseline (cost floor)
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_plan_executor.py \\
        --mode no-planner

    # Run on a different port
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_plan_executor.py \\
        --port 4001
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# ``benchmark/`` is a scripts directory, not a Python package, so we
# put it on sys.path before importing the sibling server module.
# Mirrors the REPO_ROOT pattern in run_sequential.py /
# launch_llm_classifier.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402
from run_plan_executor_server import (  # noqa: E402
    _MODES,
    MODE_PLANNER,
    _build_switchyard,
    _planner_default_response_format,
    _planner_default_temperature,
    _planner_needs_disable_reasoning,
    _target_extra_headers_for,
)

from switchyard.lib.backends.llm_target import BackendFormat  # noqa: E402
from switchyard.server.switchyard_app import build_switchyard_app  # noqa: E402

# --- Baked tested config ------------------------------------------------
# Values used during TB-Lite plan-executor validation.  Change them here
# (in one place) if the canonical testing config shifts; the
# full-control entrypoint in run_plan_executor_server.py still exposes
# them as flags for ad-hoc runs.

TESTED_BASE_URL = "https://inference-api.nvidia.com/v1"
TESTED_API_KEY_ENV = "NVIDIA_API_KEY"

# The default sweep direction is "distillation": Opus 4.7 plans, V4
# Pro executes.  Opus needs Anthropic-native wire format (adaptive
# thinking); V4 Pro uses OpenAI Chat Completions.
TESTED_EXECUTOR_BACKEND_FORMAT = BackendFormat.OPENAI
TESTED_EXECUTOR_TIMEOUT_S = 600.0
TESTED_PLANNER_TIMEOUT_S = 120.0
TESTED_PLANNER_INJECT_PLAN = True
TESTED_PLANNER_FAIL_OPEN = True
TESTED_PLANNER_MAX_REQUEST_CHARS = 16_000
# ``disable_reasoning`` is auto-detected per planner model in
# :func:`main` below — DeepSeek planners need it on (without it, V4
# misroutes JSON into reasoning_content), Bedrock-hosted planners (Opus
# 4.7) reject it (the Bedrock validator rejects the unknown
# chat_template_kwargs field).  No baked default.
TESTED_HOST = "127.0.0.1"
TESTED_LOG_LEVEL = "info"

# Default-distillation models.  Override with --planner-model /
# --executor-model.
DEFAULT_EXECUTOR_MODEL = "nvidia/deepseek-ai/evals-deepseek-v4-pro"
DEFAULT_PLANNER_MODEL = "aws/anthropic/bedrock-claude-opus-4-7"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Launch the plan-executor router Switchyard with the "
            "TB-Lite tested config baked in.  For full flag control, "
            "use benchmark/run_plan_executor_server.py."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default=MODE_PLANNER,
        help=(
            "Routing mode. 'planner' (default) runs the real planner "
            "LLM and lets it decide plan_needed per request; "
            "'no-planner' bypasses the planner entirely for the "
            "cost-floor baseline."
        ),
    )
    parser.add_argument(
        "--executor-model",
        default=DEFAULT_EXECUTOR_MODEL,
        help=(
            f"Executor model id (the model that answers the request). "
            f"Default {DEFAULT_EXECUTOR_MODEL!r}."
        ),
    )
    parser.add_argument(
        "--planner-model",
        default=DEFAULT_PLANNER_MODEL,
        help=(
            f"Planner LLM model id.  Default {DEFAULT_PLANNER_MODEL!r} — "
            "Opus 4.7 as the smart planner for the distillation "
            "configuration.  Strict Structured Outputs "
            "(``response_format={'type': 'json_schema', ...}`` built "
            "from the ``PlannerDecision`` Pydantic schema) are sent by "
            "default; Bedrock-Anthropic planners get the field "
            "omitted automatically because LiteLLM rewrites any "
            "``response_format`` into a tool-use scaffold."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=4000,
        help="Port to bind the FastAPI server to (default 4000).",
    )
    parser.add_argument(
        "--planner-cadence-n",
        type=int,
        default=2,
        help=(
            "Throttle planner LLM call to every N assistant turns "
            "(default 2, the tested config; set ``1`` to plan every "
            "turn). See run_plan_executor_server.py for full docs."
        ),
    )

    args = parser.parse_args(argv)

    api_key = os.environ.get(TESTED_API_KEY_ENV)
    if not api_key:
        print(
            f"ERROR: {TESTED_API_KEY_ENV} is not set; export it before "
            f"running.\n       e.g. export {TESTED_API_KEY_ENV}=nvapi-...",
            file=sys.stderr,
        )
        return 1

    planner_disable_reasoning = _planner_needs_disable_reasoning(args.planner_model)
    planner_temperature = _planner_default_temperature(args.planner_model)
    planner_response_format = _planner_default_response_format(args.planner_model)
    planner_extra_headers = _target_extra_headers_for(args.planner_model)

    switchyard = _build_switchyard(
        mode=args.mode,
        executor_model=args.executor_model,
        executor_api_key=api_key,
        executor_base_url=TESTED_BASE_URL,
        executor_backend_format=TESTED_EXECUTOR_BACKEND_FORMAT,
        executor_timeout_s=TESTED_EXECUTOR_TIMEOUT_S,
        planner_model=args.planner_model,
        planner_api_key=api_key,
        planner_base_url=TESTED_BASE_URL,
        planner_timeout_s=TESTED_PLANNER_TIMEOUT_S,
        planner_inject_plan=TESTED_PLANNER_INJECT_PLAN,
        planner_cadence_n=args.planner_cadence_n,
        planner_fail_open=TESTED_PLANNER_FAIL_OPEN,
        planner_max_request_chars=TESTED_PLANNER_MAX_REQUEST_CHARS,
        planner_disable_reasoning=planner_disable_reasoning,
        planner_temperature=planner_temperature,
        planner_response_format=planner_response_format,
        planner_extra_headers=planner_extra_headers,
    )

    print("Switchyard plan-executor router launcher (TB-Lite tested config)")
    print(f"  Mode:        {args.mode}")
    if args.mode == MODE_PLANNER:
        print(f"  Planner:     {args.planner_model}")
    else:
        print("  Planner:     bypassed (no LLM call)")
    print(
        f"  Executor:    {args.executor_model} "
        f"[{TESTED_EXECUTOR_BACKEND_FORMAT.value}]",
    )
    print(f"  Endpoint:    {TESTED_BASE_URL}")
    print(f"  Binding:     http://{TESTED_HOST}:{args.port}")
    print(f"  Planner cadence: every {args.planner_cadence_n} assistant turn(s)")

    uvicorn.run(
        build_switchyard_app(switchyard),
        host=TESTED_HOST,
        port=args.port,
        log_level=TESTED_LOG_LEVEL,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
