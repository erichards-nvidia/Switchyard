# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-button launcher for the turn-based router Switchyard.

Wraps :mod:`benchmark.run_turn_based_router_server` with the TB-Lite
tested config baked in.  Sibling to
:mod:`benchmark.launch_llm_classifier` and
:mod:`benchmark.launch_plan_executor` — each launcher owns its
router's tested defaults and exposes only the knobs that vary per
run.

Flexible knobs:

* ``--mode`` (``turn-based`` / ``force-strong`` / ``force-weak``)
* ``--strong-probability`` (target fraction of turns to strong)
* ``--strong-model`` / ``--weak-model``
* ``--port``

Everything else (strong format = ``anthropic`` for the default
Opus-4.7 strong; weak format = ``openai`` for V4-Pro weak; base URL =
NVIDIA Inference Hub; API key env = ``NVIDIA_API_KEY``; 600s backend
timeout) is hardcoded.  If you need to deviate, drop to
:mod:`benchmark.run_turn_based_router_server` directly.

Defaults mirror :mod:`benchmark.launch_llm_classifier`: Opus 4.7 on
Bedrock as the strong tier, DeepSeek V4 Pro (evals gateway) as the
weak tier, ``strong_probability=0.5`` (every other turn strong).

Usage::

    # Default config (Opus 4.7 strong + V4 Pro weak, 50/50 cadence)
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_turn_based_router.py

    # Heavier strong fraction (every third turn weak; rest strong)
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_turn_based_router.py \\
        --strong-probability 0.67

    # Force-strong baseline run on a different port
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_turn_based_router.py \\
        --mode force-strong --port 4001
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
from run_turn_based_router_server import (  # noqa: E402
    _MODES,
    MODE_FORCE_STRONG,
    MODE_TURN_BASED,
    TIER_STRONG,
    TIER_WEAK,
    _build_switchyard,
)

from switchyard.lib.backends.llm_target import BackendFormat  # noqa: E402
from switchyard.server.switchyard_app import build_switchyard_app  # noqa: E402

# --- Baked tested config ------------------------------------------------
# These mirror :mod:`benchmark.launch_llm_classifier` so the
# turn-based launcher and the classifier launcher target the same
# upstream configuration — useful for apples-to-apples sweeps that
# vary only the routing strategy.

TESTED_BASE_URL = "https://inference-api.nvidia.com/v1"
TESTED_API_KEY_ENV = "NVIDIA_API_KEY"
TESTED_STRONG_BACKEND_FORMAT = BackendFormat.ANTHROPIC  # Opus 4.7 on Bedrock
TESTED_WEAK_BACKEND_FORMAT = BackendFormat.OPENAI       # V4 Pro on NIH OpenAI-compat
TESTED_BACKEND_TIMEOUT_S = 600.0
TESTED_HOST = "127.0.0.1"
TESTED_LOG_LEVEL = "info"

DEFAULT_STRONG_MODEL = "aws/anthropic/bedrock-claude-opus-4-7"
DEFAULT_WEAK_MODEL = "nvidia/deepseek-ai/evals-deepseek-v4-pro"
DEFAULT_STRONG_PROBABILITY = 0.5


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Launch the turn-based router Switchyard with the TB-Lite "
            "tested config baked in.  For full flag control, use "
            "benchmark/run_turn_based_router_server.py."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default=MODE_TURN_BASED,
        help=(
            "Routing mode. 'turn-based' (default) runs the deterministic "
            "cadence schedule; 'force-strong' / 'force-weak' pin every "
            "request to one tier (no router call) for baseline runs."
        ),
    )
    parser.add_argument(
        "--strong-probability",
        type=float,
        default=DEFAULT_STRONG_PROBABILITY,
        help=(
            f"Target long-run strong fraction. Default "
            f"{DEFAULT_STRONG_PROBABILITY}.  Matches RandomRoutingConfig's "
            "knob so a turn-based vs random sweep at the same value "
            "tests determinism-vs-randomness with the same traffic split."
        ),
    )
    parser.add_argument(
        "--strong-model",
        default=DEFAULT_STRONG_MODEL,
        help=f"Strong-tier model id. Default {DEFAULT_STRONG_MODEL!r}.",
    )
    parser.add_argument(
        "--weak-model",
        default=DEFAULT_WEAK_MODEL,
        help=f"Weak-tier model id. Default {DEFAULT_WEAK_MODEL!r}.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=4000,
        help="Port to bind the FastAPI server to (default 4000).",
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

    switchyard = _build_switchyard(
        mode=args.mode,
        strong_probability=args.strong_probability,
        strong_model=args.strong_model,
        strong_api_key=api_key,
        strong_base_url=TESTED_BASE_URL,
        strong_backend_format=TESTED_STRONG_BACKEND_FORMAT,
        strong_timeout_s=TESTED_BACKEND_TIMEOUT_S,
        weak_model=args.weak_model,
        weak_api_key=api_key,
        weak_base_url=TESTED_BASE_URL,
        weak_backend_format=TESTED_WEAK_BACKEND_FORMAT,
        weak_timeout_s=TESTED_BACKEND_TIMEOUT_S,
    )

    print("Switchyard turn-based router launcher (TB-Lite tested config)")
    print(f"  Mode:        {args.mode}")
    if args.mode == MODE_TURN_BASED:
        print(f"  Cadence:     strong_probability={args.strong_probability}")
    else:
        forced = TIER_STRONG if args.mode == MODE_FORCE_STRONG else TIER_WEAK
        print(f"  Forced tier: {forced} (router bypassed)")
    print(
        f"  Strong tier: {args.strong_model} "
        f"[{TESTED_STRONG_BACKEND_FORMAT.value}]",
    )
    print(
        f"  Weak tier:   {args.weak_model} "
        f"[{TESTED_WEAK_BACKEND_FORMAT.value}]",
    )
    print(f"  Endpoint:    {TESTED_BASE_URL}")
    print(f"  Binding:     http://{TESTED_HOST}:{args.port}")

    uvicorn.run(
        build_switchyard_app(switchyard),
        host=TESTED_HOST,
        port=args.port,
        log_level=TESTED_LOG_LEVEL,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
