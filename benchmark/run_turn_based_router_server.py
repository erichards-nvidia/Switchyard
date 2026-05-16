# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoint for a Switchyard server wired with the turn-based router.

Sibling to :mod:`benchmark.run_llm_classifier_server` but for the
:class:`switchyard.router.TurnBasedRouterRequestProcessor` primitive.
Used by the ``tb-lite-turn-based-router`` skill
(``.agents/skills/tb-lite-turn-based-router/SKILL.md``) to start a
benchmark server for the deterministic-cadence sweep.

Chain shape::

    inbound HTTP request
       -> StatsRequestProcessor
       -> TurnBasedRouterRequestProcessor  (counts assistant turns,
                                            applies ceil schedule,
                                            stamps tier)
       -> DeterministicRoutingLLMBackend
           -> StatsLlmBackend(Rust-native strong backend)
           -> StatsLlmBackend(Rust-native weak   backend)
       -> StatsResponseProcessor
       -> TranslationEngine
       -> outbound HTTP response

Three modes:

* ``turn-based`` (default) — full deterministic-cadence chain.  Turn
  1 always strong; subsequent turns follow the Bresenham ceil
  schedule whose long-run rate matches ``--strong-probability``.
  Same chain shape as the classifier server's ``classifier`` mode,
  but with the turn-based router in place of the LLM classifier +
  tier selector.

* ``force-strong`` — bypass the router entirely; every request
  routes to the strong tier via :class:`FixedTierRequestProcessor`.
  Sub-millisecond routing overhead.  The all-strong baseline for
  cost-savings comparison.

* ``force-weak`` — same shape pinned to the weak tier.  The
  cost-floor baseline.

Why a script and not a CLI subcommand: same reason as the
classifier server — the turn-based primitive ships under
``switchyard.router`` but isn't promoted to a
``SwitchyardRecipes`` factory yet.  When that lands this script can
fold into ``switchyard turn-based-routing``.

Usage::

    NVIDIA_API_KEY=nvapi-... \\
    uv run python benchmark/run_turn_based_router_server.py \\
        --strong-model aws/anthropic/bedrock-claude-opus-4-7 \\
        --weak-model  nvidia/deepseek-ai/evals-deepseek-v4-pro \\
        --strong-probability 0.5 \\
        --port 4000
"""

from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.backends.multi_llm_backend import build_native_backend
from switchyard.lib.backends.stats_llm_backend import StatsLlmBackend
from switchyard.lib.processors.stats_request_processor import StatsRequestProcessor
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.roles import LLMBackend, RequestProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import Switchyard
from switchyard.router import (
    AnthropicCacheBreakpointBackend,
    DeterministicRoutingLLMBackend,
    FixedTierRequestProcessor,
    TurnBasedRouterRequestProcessor,
    TurnBasedRoutingConfig,
)
from switchyard.server.switchyard_app import build_switchyard_app
from switchyard_rust import TranslationEngine

# Mirror of ``_NIH_OSS_PROVIDERS`` in
# :mod:`benchmark.run_llm_classifier_server` — kept in sync by hand
# because the benchmark scripts are leaf scripts, not a package.  When
# adding a provider, update both files (and the matching skill rows).
_NIH_OSS_PROVIDERS: tuple[str, ...] = (
    "deepseek",
    "nemotron",
    "moonshotai",  # Kimi
    "kimi",
    "qwen",
)


def _model_is_nih_oss(model: str) -> bool:
    """True for open-source models served on NIH's vLLM/SGLang fleet.

    Mirror of :func:`benchmark.run_llm_classifier_server._model_is_nih_oss`.
    Used to gate ``X-Inference-Priority: batch`` (benchmarking-gateway
    routing) and the ``enable_thinking=False`` ``extra_body`` hint —
    both are benign or load-bearing on OSS-on-NIH paths but break on
    vendor-proxy routes (Bedrock-Anthropic returns 500/400 respectively).
    """
    m = model.lower()
    return any(p in m for p in _NIH_OSS_PROVIDERS)


def _target_extra_body_for(model: str) -> dict[str, object] | None:
    """Per-model ``extra_body`` overrides for a tier :class:`LlmTarget`.

    Mirror of :func:`benchmark.run_llm_classifier_server._target_extra_body_for`.
    DeepSeek V4 family on NIH defaults to a chain-of-thought pass
    whose latency under benchmark concurrency blows past the proxy
    gateway timeout.  ``chat_template_kwargs.enable_thinking=False``
    is the only flag that actually disables CoT on this deployment;
    pin it on the target so every outbound tier call carries it.
    """
    if "deepseek-v4" in model:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


def _target_extra_headers_for(model: str) -> dict[str, str] | None:
    """Per-model ``extra_headers`` overrides for a tier :class:`LlmTarget`.

    Mirror of :func:`benchmark.run_llm_classifier_server._target_extra_headers_for`.
    OSS-on-NIH models get ``X-Inference-Priority: batch`` (routes
    through NIH's benchmarking gateway, bypassing the regular gateway's
    ~6-minute timeout).  Vendor-proxy routes (Bedrock-Anthropic) do
    not — empirically the header triggers an alternate IAM-bound
    route that returns 500.
    """
    if _model_is_nih_oss(model):
        return {"X-Inference-Priority": "batch"}
    return None


# ``--mode`` values.  ``turn-based`` is the production routing chain;
# the two ``force-*`` modes bypass the router to pin every request at
# one tier for all-strong / all-weak baselines.
MODE_TURN_BASED = "turn-based"
MODE_FORCE_STRONG = "force-strong"
MODE_FORCE_WEAK = "force-weak"
_MODES = (MODE_TURN_BASED, MODE_FORCE_STRONG, MODE_FORCE_WEAK)

# Tier labels — matches the classifier server's convention so the
# DeterministicRoutingLLMBackend tier-map dispatch is identical.
TIER_STRONG = "strong"
TIER_WEAK = "weak"


def _parse_backend_format(value: str) -> BackendFormat:
    _SUPPORTED = ("openai", "anthropic", "auto")
    try:
        return BackendFormat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid backend format {value!r}; choose one of {list(_SUPPORTED)}",
        ) from exc


def _build_switchyard(
    *,
    mode: str,
    strong_probability: float,
    strong_model: str,
    strong_api_key: str,
    strong_base_url: str,
    strong_backend_format: BackendFormat,
    strong_timeout_s: float,
    weak_model: str,
    weak_api_key: str,
    weak_base_url: str,
    weak_backend_format: BackendFormat,
    weak_timeout_s: float,
) -> Switchyard:
    """Hand-assemble the routing chain for the chosen ``mode``.

    Same per-tier infrastructure as
    :mod:`benchmark.run_llm_classifier_server` — Rust-native backends
    wrapped in :class:`StatsLlmBackend`, dispatched via
    :class:`DeterministicRoutingLLMBackend` — but the request-side
    processor varies:

    * ``turn-based``: :class:`TurnBasedRouterRequestProcessor` reads
      the conversation history, counts assistant turns, applies the
      Bresenham ceil schedule, stamps the chosen tier.  No LLM call,
      no extra token spend.

    * ``force-strong`` / ``force-weak``: :class:`FixedTierRequestProcessor`
      stamps the pinned tier unconditionally.
    """
    stats = StatsAccumulator()

    strong_target = LlmTarget(
        id=TIER_STRONG,
        model=strong_model,
        format=strong_backend_format,
        api_key=strong_api_key,
        base_url=strong_base_url,
        timeout_secs=strong_timeout_s,
        extra_body=_target_extra_body_for(strong_model),
        extra_headers=_target_extra_headers_for(strong_model),
    )
    weak_target = LlmTarget(
        id=TIER_WEAK,
        model=weak_model,
        format=weak_backend_format,
        api_key=weak_api_key,
        base_url=weak_base_url,
        timeout_secs=weak_timeout_s,
        extra_body=_target_extra_body_for(weak_model),
        extra_headers=_target_extra_headers_for(weak_model),
    )

    # Wrap each Anthropic-format tier's backend with the cache
    # breakpoint wrapper so the per-tier outbound body carries
    # ``cache_control`` markers (system + last-message anchors) when
    # it reaches Bedrock / Anthropic.  Non-Anthropic tiers (OpenAI-
    # format upstreams, vLLM, NIM endpoints with server-side prefix
    # caching) get the plain Rust-native backend — markers would be
    # ignored at best, rejected by strict gateways at worst.
    #
    # Wrapper sits **outside** :class:`StatsLlmBackend`: Stats
    # requires a Rust-native inner backend, and the wrapper is a
    # Python-only :class:`LLMBackend` subclass.  Either order gives
    # the same accounting since Stats reads the response usage from
    # the inner native call, and the wrapper does not mutate that
    # response.
    #
    # The wrapper does the OpenAI Chat → Anthropic Messages
    # translation **inside** its ``call`` so the chain-level
    # request_type stays in the client's inbound shape and the
    # terminal TranslationEngine correctly translates the response
    # back to whatever the client expected.
    strong_backend: LLMBackend = StatsLlmBackend(
        build_native_backend(strong_target), stats,
    )
    if strong_backend_format == BackendFormat.ANTHROPIC:
        strong_backend = AnthropicCacheBreakpointBackend(strong_backend)

    weak_backend: LLMBackend = StatsLlmBackend(
        build_native_backend(weak_target), stats,
    )
    if weak_backend_format == BackendFormat.ANTHROPIC:
        weak_backend = AnthropicCacheBreakpointBackend(weak_backend)

    backend = DeterministicRoutingLLMBackend(
        tiers={
            TIER_STRONG: (strong_backend, strong_model),
            TIER_WEAK: (weak_backend, weak_model),
        },
        default_tier=TIER_STRONG,
    )

    if mode == MODE_FORCE_STRONG:
        request_processors: list[RequestProcessor] = [
            StatsRequestProcessor(),
            FixedTierRequestProcessor(TIER_STRONG),
        ]
    elif mode == MODE_FORCE_WEAK:
        request_processors = [
            StatsRequestProcessor(),
            FixedTierRequestProcessor(TIER_WEAK),
        ]
    elif mode == MODE_TURN_BASED:
        router = TurnBasedRouterRequestProcessor(
            TurnBasedRoutingConfig(
                strong_tier=TIER_STRONG,
                weak_tier=TIER_WEAK,
                strong_probability=strong_probability,
            ),
        )
        request_processors = [StatsRequestProcessor(), router]
    else:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {list(_MODES)}",
        )

    return Switchyard(
        request_processors=request_processors,
        backend=backend,
        response_processors=[StatsResponseProcessor(stats)],
        translator=TranslationEngine(),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    # --- Mode --------------------------------------------------------
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default=MODE_TURN_BASED,
        help=(
            "Routing mode: 'turn-based' (default; deterministic cadence "
            "approximating --strong-probability), 'force-strong' (all "
            "requests to strong tier, router bypassed), or 'force-weak'."
        ),
    )

    # --- Cadence -----------------------------------------------------
    parser.add_argument(
        "--strong-probability",
        type=float,
        default=0.5,
        help=(
            "Target long-run fraction of turns routed to the strong "
            "tier when --mode is 'turn-based'.  Default 0.5 (every "
            "other turn strong).  Mirrors the same knob on "
            "switchyard.lib.factories.random_routing.RandomRoutingConfig, "
            "so a turn-based vs random sweep at the same probability "
            "tests determinism-vs-randomness with the same long-run "
            "traffic split.  Ignored in --mode 'force-strong' / 'force-weak'."
        ),
    )

    # --- Backend (strong + weak) -------------------------------------
    parser.add_argument(
        "--strong-model",
        default="aws/anthropic/bedrock-claude-opus-4-7",
        help=(
            "Strong-tier model id.  Default Opus 4.7 on Bedrock — the "
            "cost-savings baseline anchor model.  No LiteLLM prefix; "
            "the backend forwards verbatim."
        ),
    )
    parser.add_argument(
        "--weak-model",
        default="nvidia/deepseek-ai/evals-deepseek-v4-pro",
        help=(
            "Weak-tier model id.  Default DeepSeek V4 Pro on NIH's "
            "evals gateway (benchmarking gateway variant — no 6-min "
            "request timeout)."
        ),
    )
    parser.add_argument(
        "--strong-backend-format",
        type=_parse_backend_format,
        default=BackendFormat.OPENAI,
        help=(
            "Wire format for the strong tier: 'openai' (Chat Completions) "
            "or 'anthropic' (/v1/messages).  Use 'anthropic' for Opus "
            "4.7 on Bedrock to get adaptive thinking working."
        ),
    )
    parser.add_argument(
        "--weak-backend-format",
        type=_parse_backend_format,
        default=BackendFormat.OPENAI,
        help="Wire format for the weak tier (default 'openai').",
    )
    parser.add_argument(
        "--base-url",
        default="https://inference-api.nvidia.com/v1",
        help="OpenAI-compatible upstream base URL shared by both tiers.",
    )
    parser.add_argument(
        "--strong-base-url",
        default=None,
        help="Override base URL for the strong tier (defaults to --base-url).",
    )
    parser.add_argument(
        "--weak-base-url",
        default=None,
        help="Override base URL for the weak tier (defaults to --base-url).",
    )
    parser.add_argument(
        "--api-key-env",
        default="NVIDIA_API_KEY",
        help="Env var holding the upstream API key shared by both tiers.",
    )
    parser.add_argument(
        "--strong-api-key-env",
        default=None,
        help="Override env var name for the strong tier (defaults to --api-key-env).",
    )
    parser.add_argument(
        "--weak-api-key-env",
        default=None,
        help="Override env var name for the weak tier (defaults to --api-key-env).",
    )
    parser.add_argument(
        "--backend-timeout-s",
        type=float,
        default=600.0,
        help=(
            "Per-request HTTP timeout for both tier backends.  Default "
            "600s — TB-class agent calls can be minutes; upstream "
            "proxy gateway typically caps at ~6 minutes regardless."
        ),
    )

    # --- Server ------------------------------------------------------
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default 127.0.0.1; use 0.0.0.0 for remote).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=4000,
        help="Port to bind the FastAPI server to (default 4000).",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="Uvicorn log level (default info).",
    )

    args = parser.parse_args(argv)

    shared_key_env = args.api_key_env
    if not os.environ.get(shared_key_env):
        print(
            f"ERROR: environment variable {shared_key_env} is not set.",
            file=sys.stderr,
        )
        return 1

    strong_key_env = args.strong_api_key_env or shared_key_env
    weak_key_env = args.weak_api_key_env or shared_key_env
    for env in {strong_key_env, weak_key_env}:
        if not os.environ.get(env):
            print(
                f"ERROR: environment variable {env} is not set.",
                file=sys.stderr,
            )
            return 1

    switchyard = _build_switchyard(
        mode=args.mode,
        strong_probability=args.strong_probability,
        strong_model=args.strong_model,
        strong_api_key=os.environ[strong_key_env],
        strong_base_url=args.strong_base_url or args.base_url,
        strong_backend_format=args.strong_backend_format,
        strong_timeout_s=args.backend_timeout_s,
        weak_model=args.weak_model,
        weak_api_key=os.environ[weak_key_env],
        weak_base_url=args.weak_base_url or args.base_url,
        weak_backend_format=args.weak_backend_format,
        weak_timeout_s=args.backend_timeout_s,
    )

    print("Switchyard turn-based router benchmark server")
    print(f"  Mode:        {args.mode}")
    if args.mode == MODE_TURN_BASED:
        print(f"  Cadence:     strong_probability={args.strong_probability}")
    else:
        forced = TIER_STRONG if args.mode == MODE_FORCE_STRONG else TIER_WEAK
        print(f"  Forced tier: {forced} (router bypassed)")
    print(
        f"  Strong tier: {args.strong_model} "
        f"[{args.strong_backend_format.value}] @ "
        f"{args.strong_base_url or args.base_url}",
    )
    print(
        f"  Weak tier:   {args.weak_model} "
        f"[{args.weak_backend_format.value}] @ "
        f"{args.weak_base_url or args.base_url}",
    )
    print(f"  Binding:     http://{args.host}:{args.port}")

    uvicorn.run(
        build_switchyard_app(switchyard),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
