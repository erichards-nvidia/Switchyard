# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-button launcher for the LLM-classifier router Switchyard.

Wraps :mod:`benchmark.run_llm_classifier_server` with the TB-Lite
validation config baked in so a colleague can start the same
Switchyard instance we benchmarked without remembering the full flag
list. Sibling to whatever ``launch_<router>.py`` we eventually add
for other routers — each launcher owns its router's tested defaults
and exposes only the knobs that vary per run.

Flexible knobs:

* ``--strong-model`` / ``--weak-model`` / ``--classifier-model``
* ``--mode`` (``classifier`` / ``force-strong`` / ``force-weak``)
* ``--profile`` (``coding_agent`` / ``general`` / ``openclaw``)
* ``--port``

Everything else (strong format = ``anthropic``, weak format =
``openai``, base URL = NVIDIA Inference Hub, API key env =
``NVIDIA_API_KEY``, 600s backend timeout, 30s classifier timeout,
``classifier_min_confidence=0.0``, classifier ``fail_open=True``,
``recent_turn_window=4``) is hardcoded to the values used during
TB-Lite validation. If you need to deviate from any of these, drop
to :mod:`benchmark.run_llm_classifier_server` directly — it exposes
the full surface.

Usage::

    # Default tested config
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_llm_classifier.py

    # Swap the strong model (e.g. for an A/B against GPT-5.2)
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_llm_classifier.py \\
        --strong-model openai/openai/gpt-5.2

    # Force-strong baseline run on a different port
    NVIDIA_API_KEY=nvapi-... uv run python benchmark/launch_llm_classifier.py \\
        --mode force-strong --port 4001
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# ``benchmark/`` is a scripts directory, not a Python package, so we
# put it on sys.path before importing the sibling server module.
# Mirrors the REPO_ROOT pattern in ``run_sequential.py``.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402
from run_llm_classifier_server import (  # noqa: E402
    _MODES,
    _PROFILE_FACTORIES,
    MODE_CLASSIFIER,
    MODE_FORCE_STRONG,
    TIER_STRONG,
    TIER_WEAK,
    _build_switchyard,
)

from switchyard.lib.backends.llm_target import BackendFormat  # noqa: E402
from switchyard.server.switchyard_app import build_switchyard_app  # noqa: E402

# --- Baked tested config -------------------------------------------------
# These are the values used during TB-Lite validation. Change them here
# (in one place) if the canonical testing config changes; the full-control
# entrypoint in run_llm_classifier_server.py still exposes them as flags
# for ad-hoc runs.

TESTED_BASE_URL = "https://inference-api.nvidia.com/v1"
TESTED_API_KEY_ENV = "NVIDIA_API_KEY"
TESTED_STRONG_BACKEND_FORMAT = BackendFormat.ANTHROPIC
TESTED_WEAK_BACKEND_FORMAT = BackendFormat.OPENAI
TESTED_BACKEND_TIMEOUT_S = 600.0
TESTED_CLASSIFIER_TIMEOUT_S = 30.0
TESTED_CLASSIFIER_MIN_CONFIDENCE = 0.0
TESTED_CLASSIFIER_FAIL_OPEN = True
TESTED_CLASSIFIER_RECENT_TURN_WINDOW = 4
TESTED_HOST = "127.0.0.1"
TESTED_LOG_LEVEL = "info"

DEFAULT_STRONG_MODEL = "aws/anthropic/bedrock-claude-opus-4-7"
DEFAULT_WEAK_MODEL = "nvidia/deepseek-ai/evals-deepseek-v4-pro"
DEFAULT_CLASSIFIER_MODEL = "nvidia/deepseek-ai/deepseek-v4-flash"
DEFAULT_PROFILE = "coding_agent"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Launch the LLM-classifier router Switchyard with the TB-Lite "
            "tested config baked in. For full flag control, use "
            "benchmark/run_llm_classifier_server.py."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default=MODE_CLASSIFIER,
        help=(
            "Routing mode. 'classifier' (default) runs the real LLM "
            "classifier; 'force-strong' / 'force-weak' pin every request "
            "to one tier (no classifier call) for baseline runs."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=sorted(_PROFILE_FACTORIES),
        default=DEFAULT_PROFILE,
        help=(
            "Classifier profile bundle. 'coding_agent' (default) is the "
            "TB-Lite / Terminus-2 setup; 'general' for mixed traffic; "
            "'openclaw' for personal-assistant messaging channels."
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
        "--classifier-model",
        default=DEFAULT_CLASSIFIER_MODEL,
        help=(
            f"Classifier LLM model id. Default {DEFAULT_CLASSIFIER_MODEL!r}. "
            "Must support response_format=json_object."
        ),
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

    profile = _PROFILE_FACTORIES[args.profile](
        weak=TIER_WEAK,
        strong=TIER_STRONG,
    )

    switchyard = _build_switchyard(
        mode=args.mode,
        profile=profile,
        classifier_model=args.classifier_model,
        classifier_api_key=api_key,
        classifier_base_url=TESTED_BASE_URL,
        classifier_timeout_s=TESTED_CLASSIFIER_TIMEOUT_S,
        classifier_min_confidence=TESTED_CLASSIFIER_MIN_CONFIDENCE,
        classifier_fail_open=TESTED_CLASSIFIER_FAIL_OPEN,
        classifier_recent_turn_window=TESTED_CLASSIFIER_RECENT_TURN_WINDOW,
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

    print("Switchyard LLM-classifier router launcher (TB-Lite tested config)")
    print(f"  Mode:        {args.mode}")
    if args.mode == MODE_CLASSIFIER:
        print(f"  Profile:     {args.profile}")
        print(f"  Classifier:  {args.classifier_model}")
    else:
        forced_tier = TIER_STRONG if args.mode == MODE_FORCE_STRONG else TIER_WEAK
        print(f"  Forced tier: {forced_tier} (classifier bypassed)")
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
