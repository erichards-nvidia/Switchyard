# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoint for a Switchyard server wired with the plan-executor chain.

Sibling to :mod:`benchmark.run_llm_classifier_server` but for the
:mod:`switchyard.router.plan_executor` primitive instead of the LLM
classifier.  Used by the ``tb-lite-plan-executor`` skill
(``.agents/skills/tb-lite-plan-executor/SKILL.md``) to start a
benchmark server for the planner / executor sweep.

Chain shape::

    PlanningRequestProcessor          (real planner LLM call;
                                        emits PlannerDecision)
        -> {single Rust-native executor backend}
        -> DefaultResponseTranslator

Two modes:

* ``planner`` — default; the planner LLM runs per request and decides
  ``plan_needed`` itself (see :class:`PlannerDecision`).  When the
  planner declines, the request flows through to the executor
  unmodified; when it accepts, the rendered plan is injected as the
  first system message before dispatch.
* ``no-planner`` — bypasses the planner entirely
  (``PlanningTriggerMode.DISABLED``); requests go straight to the
  executor backend.  This is the cost-floor baseline against which
  any planner-on sweep is compared.

Cost observability gap (called out in the skill too): the executor's
token / latency / cost spend is wrapped through ``StatsLlmBackend``
and shows up under ``cost_estimate.models`` on
``/v1/routing/stats``.  The planner's spend is **not** recorded into
the stats accumulator — Rust ``StatsAccumulator`` does not yet expose
a ``record_planner_usage`` method.  Until that lands, the planner tax
must be tallied separately (e.g. parsed from per-request planner
debug logs).  Backend cost reported by this server is therefore
"executor only", not "executor + planner".

Why a script and not a CLI subcommand: same reason as the classifier
server — the plan-executor primitive graduated to
:mod:`switchyard.router.plan_executor` but isn't promoted to
:class:`SwitchyardRecipes` yet.  When that lands this script can fold
into a real ``switchyard plan-executor`` subcommand.

Usage::

    NVIDIA_API_KEY=nvapi-... \\
    uv run python benchmark/run_plan_executor_server.py \\
        --executor-model aws/anthropic/bedrock-claude-opus-4-7 \\
        --planner-model nvidia/deepseek-ai/evals-deepseek-v4-pro \\
        --port 4000
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import uvicorn

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.backends.multi_llm_backend import build_native_backend
from switchyard.lib.backends.stats_llm_backend import StatsLlmBackend
from switchyard.lib.processors.empty_tool_content_normalizer import (
    EmptyToolContentNormalizer,
)
from switchyard.lib.processors.stats_request_processor import StatsRequestProcessor
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.roles import LLMBackend, RequestProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import Switchyard
from switchyard.router._structured_output import build_response_format
from switchyard.router.plan_executor import (
    PlanningConfig,
    PlanningRequestProcessor,
    PlanningTriggerMode,
)
from switchyard.router.plan_executor.plan import PlannerDecision
from switchyard.server.switchyard_app import build_switchyard_app
from switchyard_rust import TranslationEngine

# Why stats wrapping happens on the executor (not around the whole
# chain): post Rust-core merge, ``StatsLlmBackend`` is a Rust binding
# that strictly requires another Rust-native backend to wrap.  The
# executor produced by :func:`build_native_backend` is Rust-native,
# so wrapping it directly is correct.  The planner runs as a Python
# ``RequestProcessor`` *before* dispatch and isn't a backend at all —
# its spend is not currently observable through the stats endpoint
# (see "Cost observability gap" in the module docstring).


def _executor_extra_body_for(model: str) -> dict[str, object] | None:
    """Per-model ``extra_body`` overrides for the executor :class:`LlmTarget`.

    Several OSS-on-NIH reasoning models default to a chain-of-thought
    pass that (a) routes the actual content into
    ``reasoning_content`` and leaves ``content`` empty (breaks the
    chain), and (b) adds latency that blows past the proxy gateway
    timeout under benchmark concurrency.  ``chat_template_kwargs.enable_thinking=False``
    is the only flag that disables CoT on this deployment
    (``reasoning_effort``, ``thinking``, ``thinking_budget`` all
    no-op).  Pin it on the target so every outbound executor call
    carries it.

    Currently applies to:
      * DeepSeek V4 family (Flash, Pro, evals-*) — confirmed in
        practice with empty-content failures.
      * Nemotron 3 Super (long-ctx) — same misroute behavior; smoke
        verified 2026-05-15 that without the hint, content is empty
        and reasoning_content carries the answer.

    Kimi and Qwen are not yet covered here because they have not
    been observed to misroute — add them if you observe the same
    failure mode.
    """
    if "deepseek-v4" in model or "nemotron" in model:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


# Mirror of ``_NIH_OSS_PROVIDERS`` in
# :mod:`benchmark.run_llm_classifier_server` — kept in sync by hand
# because both benchmark scripts are leaf scripts, not a package.  When
# adding a provider, update both files (and the matching skill rows).
_NIH_OSS_PROVIDERS: tuple[str, ...] = (
    "deepseek",
    "nemotron",
    "moonshotai",  # Kimi
    "kimi",
    "qwen",
)


def _model_is_nih_oss(model: str) -> bool:
    """True if ``model`` is open-source served on NIH's vLLM/SGLang fleet.

    Mirror of :func:`_model_is_nih_oss` in
    :mod:`benchmark.run_llm_classifier_server`.  Used to gate
    ``X-Inference-Priority: batch`` (benchmarking-gateway routing) and
    the ``enable_thinking=False`` ``extra_body`` hint — both are
    benign or load-bearing on OSS-on-NIH paths but break on vendor-
    proxy routes (Bedrock-Anthropic returns 500/400 respectively).
    """
    m = model.lower()
    return any(p in m for p in _NIH_OSS_PROVIDERS)


def _planner_needs_disable_reasoning(planner_model: str) -> bool:
    """Whether the planner's upstream needs the ``enable_thinking=False`` hint.

    Required for OSS-on-NIH models (DeepSeek V4 Flash / Pro, Nemotron,
    Kimi, Qwen — any vLLM/SGLang-served path with reasoning enabled
    by default); rejected by vendor proxies (Anthropic Opus on
    Bedrock 400s with ``"chat_template_kwargs: Extra inputs are not
    permitted"``).  Uses the same allowlist as
    :func:`_target_extra_headers_for` so a model that gets the
    batch-priority header also gets the no-CoT hint.
    """
    return _model_is_nih_oss(planner_model)


def _planner_default_temperature(planner_model: str) -> float | None:
    """Default planner temperature for a given upstream.

    Most OpenAI-compatible upstreams accept ``temperature=0`` and use
    it for deterministic JSON output.  Bedrock-hosted Anthropic
    models reject the field entirely with ``"temperature is deprecated
    for this model"`` (verified empirically against
    ``aws/anthropic/bedrock-claude-opus-4-7``) — for those, omit the
    field so the upstream uses its own default.

    Returns ``None`` for Bedrock-hosted models (omit temperature),
    ``0.0`` otherwise (deterministic).
    """
    if _planner_is_anthropic_bedrock(planner_model):
        return None
    return 0.0


def _planner_default_response_format(planner_model: str) -> dict[str, Any] | None:
    """Default ``response_format`` for a planner upstream.

    Most OpenAI-compatible upstreams accept the strict Structured
    Outputs shape built from the :class:`PlannerDecision` schema and
    use it to constrain the decoder — matches the LLM-classifier
    pattern (``structured_output_mode="json_schema"`` by default,
    Pydantic schema → ``response_format={"type":"json_schema",
    "json_schema":{"strict":True,…}}``).

    Anthropic-via-LiteLLM (Bedrock Opus) does not accept any
    ``response_format`` value: LiteLLM rewrites it into a tool-use
    scaffold to coerce Anthropic's Messages API into emitting JSON,
    but the resulting JSON comes back in ``tool_calls`` rather than
    ``content`` — verified empirically against
    ``aws/anthropic/bedrock-claude-opus-4-7``, where ``content`` came
    back as the literal ``{}``.  For those upstreams, omit the field
    and rely on the system prompt to coax JSON-only output (Opus
    follows JSON-only instructions reliably).

    Returns ``None`` for Bedrock-hosted Anthropic models (omit), the
    strict ``json_schema`` payload built from :class:`PlannerDecision`
    otherwise.
    """
    if _planner_is_anthropic_bedrock(planner_model):
        return None
    return build_response_format(PlannerDecision, "json_schema")


def _planner_is_anthropic_bedrock(planner_model: str) -> bool:
    """Whether the planner upstream is the LiteLLM-Bedrock-Anthropic path.

    Substring-match heuristic on the model id; matches the convention
    used by other detection helpers in this file.  Captures the
    ``aws/anthropic/bedrock-…`` ids carried through to NIH's Bedrock
    proxy.
    """
    model_lower = planner_model.lower()
    return "bedrock" in model_lower or model_lower.startswith("aws/anthropic")


def _target_extra_headers_for(model: str) -> dict[str, str] | None:
    """Per-model ``extra_headers`` overrides for any outbound call from
    this script — the executor :class:`LlmTarget` *and* the planner's
    own LLM client.

    Mirror of :func:`_target_extra_headers_for` in
    :mod:`benchmark.run_llm_classifier_server`.  Sends
    ``X-Inference-Priority: batch`` iff the model is in
    :data:`_NIH_OSS_PROVIDERS`.  The header is empirically *not* benign
    on NIH's Bedrock-anthropic proxy (it triggers an alternate IAM-
    bound route that returns 500), so we must not blanket-apply.
    """
    if _model_is_nih_oss(model):
        return {"X-Inference-Priority": "batch"}
    return None


# ``--mode`` values.  ``planner`` is the production setup; ``no-planner``
# is the cost-floor baseline (DISABLED trigger, no planner call).
MODE_PLANNER = "planner"
MODE_NO_PLANNER = "no-planner"
_MODES = (MODE_PLANNER, MODE_NO_PLANNER)

# Sole backend label; the plan-executor chain has one executor, not a
# multi-tier dispatcher like the classifier chain.
TIER_EXECUTOR = "executor"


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
    executor_model: str,
    executor_api_key: str,
    executor_base_url: str,
    executor_backend_format: BackendFormat,
    executor_timeout_s: float,
    planner_model: str,
    planner_api_key: str,
    planner_base_url: str,
    planner_timeout_s: float,
    planner_inject_plan: bool,
    planner_cadence_n: int,
    planner_fail_open: bool,
    planner_max_request_chars: int,
    planner_disable_reasoning: bool,
    planner_temperature: float | None,
    planner_response_format: dict[str, Any] | None,
    planner_extra_headers: dict[str, str] | None,
) -> Switchyard:
    """Hand-assemble the plan-executor chain for the chosen ``mode``.

    Modes:
      * ``planner`` — full chain: ``PlanningRequestProcessor`` ->
        executor backend.  Planner LLM runs per request, decides
        ``plan_needed``, optionally injects the rendered plan.
      * ``no-planner`` — bypass: ``PlanningTriggerMode.DISABLED`` (the
        planner code path is still wired in for symmetry, but the
        processor short-circuits with no LLM call).

    No recipe for this yet, so the benchmark script wires it directly.
    """
    stats = StatsAccumulator()

    executor_target = LlmTarget(
        id=TIER_EXECUTOR,
        model=executor_model,
        format=executor_backend_format,
        api_key=executor_api_key,
        base_url=executor_base_url,
        timeout_secs=executor_timeout_s,
        extra_body=_executor_extra_body_for(executor_model),
        extra_headers=_target_extra_headers_for(executor_model),
    )
    executor: LLMBackend = StatsLlmBackend(
        build_native_backend(executor_target),
        stats,
    )

    request_processors: list[RequestProcessor] = [StatsRequestProcessor()]
    # NVIDIA NIM's LiteLLM adapter for Nemotron-3-Nano rejects requests with
    # any ``role: "tool"`` message whose ``content`` is empty (HTTP 400
    # "message content cannot be empty"). Harbor + terminus-2 routinely
    # produces such tool turns (empty command output, empty file read).
    # Other Nemotron variants share the same guard; gate by substring.
    if "nemotron" in executor_model.lower():
        request_processors.append(EmptyToolContentNormalizer())
    if mode == MODE_PLANNER:
        trigger = PlanningTriggerMode.ALWAYS
    elif mode == MODE_NO_PLANNER:
        trigger = PlanningTriggerMode.DISABLED
    else:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {list(_MODES)}",
        )

    # Always instantiate the planner processor — even in
    # ``no-planner`` mode — so the chain shape doesn't depend on the
    # mode flag.  ``DISABLED`` short-circuits the LLM call inside
    # ``PlanningRequestProcessor.process``.  Threading ``stats`` into
    # the planner routes its spend + failure rate into the
    # ``planner`` bucket on ``/v1/routing/stats`` (parallel to the
    # ``classifier`` bucket the LLM-classifier server uses).
    planner = PlanningRequestProcessor(
        PlanningConfig(
            model=planner_model,
            api_key=planner_api_key,
            base_url=planner_base_url,
            timeout_s=planner_timeout_s,
            trigger_mode=trigger,
            inject_plan=planner_inject_plan,
            fail_open=planner_fail_open,
            max_request_chars=planner_max_request_chars,
            disable_reasoning=planner_disable_reasoning,
            temperature=planner_temperature,
            response_format=planner_response_format,
            extra_headers=planner_extra_headers,
            cadence_n=planner_cadence_n,
        ),
        stats_accumulator=stats,
    )
    request_processors.append(planner)

    return Switchyard(
        request_processors=request_processors,
        backend=executor,
        response_processors=[StatsResponseProcessor(stats)],
        translator=TranslationEngine(),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    # --- Mode --------------------------------------------------------
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default=MODE_PLANNER,
        help=(
            "Routing mode: 'planner' (default; real planner LLM runs "
            "per request and decides plan_needed itself) or "
            "'no-planner' (PlanningTriggerMode.DISABLED — bypasses the "
            "planner entirely, requests flow straight to the executor). "
            "Use 'no-planner' for the cost-floor baseline in a "
            "sequential planner-vs-no-planner sweep."
        ),
    )

    # --- Executor ----------------------------------------------------
    parser.add_argument(
        "--executor-model",
        default="nvidia/deepseek-ai/evals-deepseek-v4-pro",
        help=(
            "Executor model id (the model that actually answers the "
            "request after the planner has run).  Default "
            "``nvidia/deepseek-ai/evals-deepseek-v4-pro`` — the "
            "benchmarking-gateway variant of V4 Pro.  Pass the model id "
            "exactly as the upstream expects; no LiteLLM-style prefix."
        ),
    )
    parser.add_argument(
        "--executor-backend-format",
        type=_parse_backend_format,
        default=BackendFormat.OPENAI,
        help=(
            "Wire format for the executor: 'openai' (Chat Completions) "
            "or 'anthropic' (/v1/messages).  Use 'anthropic' for Opus "
            "4.7 on Bedrock to get adaptive thinking working."
        ),
    )
    parser.add_argument(
        "--executor-base-url",
        default=None,
        help="Override base URL for the executor (defaults to --base-url).",
    )
    parser.add_argument(
        "--executor-api-key-env",
        default=None,
        help="Override env var name for the executor (defaults to --api-key-env).",
    )
    parser.add_argument(
        "--backend-timeout-s",
        type=float,
        default=600.0,
        help=(
            "Per-request executor timeout in seconds (default 600).  "
            "TB-class agent loops can be minutes; the upstream proxy "
            "gateway typically caps at ~6 minutes regardless."
        ),
    )

    # --- Planner -----------------------------------------------------
    parser.add_argument(
        "--planner-model",
        default="aws/anthropic/bedrock-claude-opus-4-7",
        help=(
            "Planner LLM model id.  Default "
            "``aws/anthropic/bedrock-claude-opus-4-7`` — Opus 4.7 on "
            "Bedrock as the smart planner for the distillation "
            "experiment (Opus plans, V4 Pro executes).  Swap to "
            "``nvidia/deepseek-ai/evals-deepseek-v4-pro`` for the "
            "cheap-planner sweep configuration.  Must support "
            "``response_format={'type': 'json_object'}``."
        ),
    )
    parser.add_argument(
        "--planner-base-url",
        default=None,
        help="Override base URL for the planner (defaults to --base-url).",
    )
    parser.add_argument(
        "--planner-api-key-env",
        default=None,
        help="Override env var name for the planner (defaults to --api-key-env).",
    )
    parser.add_argument(
        "--planner-timeout-s",
        type=float,
        default=120.0,
        help=(
            "Planner LLM timeout in seconds (default 120).  Higher than "
            "the classifier's 30s because planner outputs are longer "
            "(full decomposition) and Opus 4.7 with adaptive thinking "
            "can take a while.  Planner failures fail-open by default "
            "so a timeout doesn't break the request — see "
            "--planner-fail-closed."
        ),
    )
    parser.add_argument(
        "--planner-fail-closed",
        action="store_true",
        help=(
            "By default the planner fails open (a planner error or "
            "timeout leaves the request unmodified and lets it flow to "
            "the executor).  Pass this flag to surface planner errors "
            "as 5xx to the client — useful in strict-test environments."
        ),
    )
    parser.add_argument(
        "--planner-no-inject",
        action="store_true",
        help=(
            "When set, the planner runs and stamps the decision on "
            "ctx.metadata but does **not** inject the rendered plan "
            "into the outbound request body.  Useful for measuring the "
            "planner's classification-only contribution (does picking "
            "plan_needed correlate with task complexity?) without the "
            "prompt-injection confound."
        ),
    )
    parser.add_argument(
        "--planner-cadence-n",
        type=int,
        default=2,
        help=(
            "Throttle the planner LLM call to roughly every N "
            "assistant turns (default 2, matching the tested config; "
            "set ``1`` to plan every turn).  Counts ``role: 'assistant'`` "
            "messages in the request; fires when ``n_assistant %% N == "
            "0``.  See "
            "``.agents/skills/tb-lite-plan-executor/SKILL.md`` for the "
            "Nemotron-Nano cadence sweep showing N=2 maximises solves "
            "at acceptable Opus cost."
        ),
    )
    parser.add_argument(
        "--planner-max-request-chars",
        type=int,
        default=16_000,
        help=(
            "Cap on the request summary string the planner sees, in "
            "characters (default 16_000).  Truncates the JSON dump of "
            "the inbound request body so a huge agent-loop turn doesn't "
            "blow the planner's context."
        ),
    )
    parser.add_argument(
        "--planner-temperature",
        default=None,
        help=(
            "Override the planner sampling temperature.  Accepts a "
            "float (e.g. ``0`` for greedy decoding) or the literal "
            "``omit`` to drop the field from the request entirely.  "
            "Default behavior is auto-detect: ``0.0`` on most upstreams "
            "but ``omit`` for Bedrock-hosted Anthropic models, which "
            "400 with ``\"temperature is deprecated for this model\"`` "
            "when the field is present.  Override only if you have a "
            "specific reason."
        ),
    )
    parser.add_argument(
        "--planner-disable-reasoning",
        choices=["auto", "always", "never"],
        default="auto",
        help=(
            "Controls whether the planner call passes "
            "``chat_template_kwargs.enable_thinking=False`` as "
            "extra_body.  Required for DeepSeek V4 planners (without "
            "it, V4 misroutes structured-JSON into reasoning_content "
            "and content comes back empty).  Rejected by Bedrock-hosted "
            "models such as Opus 4.7 — they 400 on the unknown "
            "chat_template_kwargs field, which leaves the planner "
            "fail-opening on every request.  Modes: 'auto' (default; "
            "on iff 'deepseek' is in the planner model id); 'always' "
            "(force on — only safe for known DeepSeek upstreams); "
            "'never' (force off — only safe for upstreams that strictly "
            "reject the hint)."
        ),
    )

    # --- Endpoints ---------------------------------------------------
    parser.add_argument(
        "--base-url",
        default="https://inference-api.nvidia.com/v1",
        help=(
            "OpenAI-compatible upstream base URL shared by the planner "
            "and executor when no per-component override is set."
        ),
    )
    parser.add_argument(
        "--api-key-env",
        default="NVIDIA_API_KEY",
        help=(
            "Env var holding the upstream API key shared by the "
            "planner + executor unless overridden."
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

    executor_key_env = args.executor_api_key_env or shared_key_env
    planner_key_env = args.planner_api_key_env or shared_key_env
    for env in {executor_key_env, planner_key_env}:
        if not os.environ.get(env):
            print(
                f"ERROR: environment variable {env} is not set.",
                file=sys.stderr,
            )
            return 1

    if args.planner_disable_reasoning == "always":
        planner_disable_reasoning = True
    elif args.planner_disable_reasoning == "never":
        planner_disable_reasoning = False
    else:  # "auto"
        planner_disable_reasoning = _planner_needs_disable_reasoning(args.planner_model)

    if args.planner_temperature is None:
        planner_temperature = _planner_default_temperature(args.planner_model)
    elif args.planner_temperature.lower() == "omit":
        planner_temperature = None
    else:
        try:
            planner_temperature = float(args.planner_temperature)
        except ValueError:
            print(
                f"ERROR: --planner-temperature must be a float or 'omit'; "
                f"got {args.planner_temperature!r}.",
                file=sys.stderr,
            )
            return 1

    switchyard = _build_switchyard(
        mode=args.mode,
        executor_model=args.executor_model,
        executor_api_key=os.environ[executor_key_env],
        executor_base_url=args.executor_base_url or args.base_url,
        executor_backend_format=args.executor_backend_format,
        executor_timeout_s=args.backend_timeout_s,
        planner_model=args.planner_model,
        planner_api_key=os.environ[planner_key_env],
        planner_base_url=args.planner_base_url or args.base_url,
        planner_timeout_s=args.planner_timeout_s,
        planner_inject_plan=not args.planner_no_inject,
        planner_cadence_n=args.planner_cadence_n,
        planner_fail_open=not args.planner_fail_closed,
        planner_max_request_chars=args.planner_max_request_chars,
        planner_disable_reasoning=planner_disable_reasoning,
        planner_temperature=planner_temperature,
        planner_response_format=_planner_default_response_format(args.planner_model),
        planner_extra_headers=_target_extra_headers_for(args.planner_model),
    )

    print("Switchyard plan-executor benchmark server")
    print(f"  Mode:        {args.mode}")
    if args.mode == MODE_PLANNER:
        print(
            f"  Planner:     {args.planner_model} @ "
            f"{args.planner_base_url or args.base_url}",
        )
        print(
            "  Plan inject: "
            f"{'on' if not args.planner_no_inject else 'off (decision-only)'}",
        )
    else:
        print("  Planner:     bypassed (DISABLED trigger; no LLM call)")
    print(
        f"  Executor:    {args.executor_model} "
        f"[{args.executor_backend_format.value}] @ "
        f"{args.executor_base_url or args.base_url}",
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
