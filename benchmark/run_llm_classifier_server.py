# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoint for a Switchyard server wired with the experimental
LLM-classifier deterministic routing chain.

Used by the ``tb-lite-llm-classifier`` skill
(``.agents/skills/tb-lite-llm-classifier/SKILL.md``) to start a
benchmark server.

Chain shape::

    LLMClassifierRequestProcessor   (real LLM call, JSON RouteDecision out)
        -> SignalTierSelectorRequestProcessor   (signals -> "strong"/"weak")
        -> DeterministicRoutingLLMBackend       (per-tier OpenAILLMBackend)
        -> DefaultResponseTranslator

Two concrete tiers (``strong`` / ``weak``).  The classifier's four
abstract :class:`RouteTier` values are collapsed by the tier selector
according to the chosen ``--profile``:

* ``general``      — SIMPLE -> weak; MEDIUM/COMPLEX/REASONING -> strong.
* ``coding_agent`` — SIMPLE+MEDIUM -> weak; COMPLEX/REASONING -> strong.
* ``openclaw``     — SIMPLE+MEDIUM -> weak; COMPLEX/REASONING -> strong.

Each profile pairs its tier mapping with a matching classifier system
prompt and a profile-specific JSON schema (general → ``RouteSignals``,
coding-agent → ``CodingAgentRouteDecision``, openclaw →
``OpenClawRouteDecision``).

Default tier on abstain / missing-signals / unknown-tier is ``strong``
so ambiguous traffic falls *up*, not down — matches the
``fail_open=True`` posture of the classifier itself.

Why a script and not a CLI subcommand: the deterministic routing chain
graduated to :mod:`switchyard.router` but isn't promoted to
:class:`SwitchyardRecipes` yet.  When that lands this script can fold
into a real ``switchyard llm-classifier-routing`` subcommand.

Usage::

    NVIDIA_API_KEY=nvapi-... \\
    uv run python benchmark/run_llm_classifier_server.py \\
        --strong-model aws/anthropic/bedrock-claude-opus-4-7 \\
        --weak-model  nvidia/deepseek-ai/evals-deepseek-v4-pro \\
        --classifier-model nvidia/deepseek-ai/deepseek-v4-flash \\
        --port 4000
"""

from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from switchyard.cli.switchyard_cli import _add_intake_args, _resolve_intake_processors
from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.backends.multi_llm_backend import build_native_backend
from switchyard.lib.backends.stats_llm_backend import StatsLlmBackend
from switchyard.lib.processors.stats_request_processor import StatsRequestProcessor
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import Switchyard
from switchyard.router import (
    DeterministicRoutingLLMBackend,
    FixedTierRequestProcessor,
    LLMClassifierPresets,
    LLMClassifierProfile,
    LLMClassifierRequestProcessor,
    SignalTierSelectorRequestProcessor,
)
from switchyard.server.switchyard_app import build_switchyard_app
from switchyard_rust import TranslationEngine

# Why stats wrapping happens **per-tier** instead of around the whole
# deterministic backend: post Rust-core merge (May 2026), ``StatsLlmBackend``
# is a Rust binding that strictly requires another Rust-native backend
# to wrap. ``DeterministicRoutingLLMBackend`` is still a Python class
# and gets rejected. The Rust per-tier backends (``OpenAiNativeBackend`` /
# ``AnthropicNativeBackend``) built by :func:`build_native_backend` are
# Rust-native, so we wrap each of them individually with ``StatsLlmBackend``
# before handing them to ``DeterministicRoutingLLMBackend``. All wrapped
# backends share the same ``StatsAccumulator`` so per-tier token usage
# rolls up cleanly under the routed model name.

# Tier labels exposed by :class:`DeterministicRoutingLLMBackend`.
TIER_STRONG = "strong"
TIER_WEAK = "weak"


def _target_extra_body_for(model: str) -> dict[str, object] | None:
    """Return per-model ``extra_body`` overrides for ``LlmTarget``.

    DeepSeek V4 (Flash / Pro / evals-*) on NVIDIA Inference Hub
    defaults to a chain-of-thought pass whose latency under ``-n 8``
    concurrency blows past Hub's proxy gateway timeout — observed 5%
    504 rate cascading into ~75% task-level failures because each TB
    task issues many calls. The ``chat_template_kwargs.enable_thinking``
    hint is the only flag that actually disables reasoning on this
    hub deployment (``reasoning_effort=disabled``, ``thinking=False``,
    ``thinking_budget=0`` all probe to no-ops). We pin it on the
    target so every outbound call from the tier carries it,
    regardless of what the inbound caller sent. See
    :func:`switchyard_core.merge_target_extra_body` for the merge
    semantics (shallow, caller-wins on key conflicts).
    """
    if "deepseek-v4" in model:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


# Substrings identifying open-source models served by NIH's own vLLM /
# SGLang fleet (as opposed to vendor proxies like Bedrock-Anthropic or
# native OpenAI). NIH's benchmarking gateway honors
# ``X-Inference-Priority: batch`` for these and removes the ~6-min
# proxy-layer request timeout — critical for V4-class CoT models under
# ``-n 8``. For vendor-proxy paths (``aws/anthropic/…``, ``openai/openai/…``),
# the header is *not* benign: NIH's Bedrock proxy interprets it and
# switches to a route bound to an IAM role this tenant can't assume
# (HTTP 500 ``Not authorized to perform sts:AssumeRoleWithWebIdentity``),
# so we must omit the header on those calls. Substring-keyed rather
# than a hard prefix match because NIH model ids embed the provider in
# the middle segment (``nvidia/deepseek-ai/...``, ``nvidia/moonshotai/...``).
_NIH_OSS_PROVIDERS: tuple[str, ...] = (
    "deepseek",
    "nemotron",
    "moonshotai",  # Kimi
    "kimi",
    "qwen",
)


def _model_is_nih_oss(model: str) -> bool:
    """True if ``model`` is an open-source model served on NIH's own
    vLLM/SGLang fleet, where ``X-Inference-Priority: batch`` lands on
    the benchmarking gateway. False for vendor-proxy routes (Bedrock-
    Anthropic, native OpenAI), where the header is *not* benign — see
    :data:`_NIH_OSS_PROVIDERS`.
    """
    m = model.lower()
    return any(p in m for p in _NIH_OSS_PROVIDERS)


def _target_extra_headers_for(model: str) -> dict[str, str] | None:
    """Return per-model ``extra_headers`` overrides for any outbound call
    from this script (strong / weak tier targets *and* the classifier's
    own LLM client).

    Sends ``X-Inference-Priority: batch`` iff the model is in
    :data:`_NIH_OSS_PROVIDERS`. The header is empirically *not* benign on
    NIH's Bedrock-anthropic proxy (it triggers an alternate IAM-bound
    route that returns 500), so we must not blanket-apply.
    """
    if _model_is_nih_oss(model):
        return {"X-Inference-Priority": "batch"}
    return None


def _classifier_needs_disable_reasoning(classifier_model: str) -> bool:
    """Whether the classifier's upstream needs the ``enable_thinking=False``
    hint.

    Mirror of :func:`_planner_needs_disable_reasoning` in
    :mod:`benchmark.run_plan_executor_server`.  Required for OSS-on-NIH
    models (DeepSeek V4 Flash / Pro, Nemotron, Kimi, Qwen — any
    vLLM/SGLang-served path with reasoning enabled by default);
    rejected by vendor proxies (Anthropic Opus on Bedrock 400s with
    ``"chat_template_kwargs: Extra inputs are not permitted"``).  The
    classifier library default
    (:attr:`LLMClassifierConfig.disable_reasoning`) stays ``True``
    because the typical classifier deployment is DeepSeek V4 Flash;
    this auto-detect kicks in only when a benchmark caller swaps the
    classifier model to a Bedrock/vendor-proxy id.
    """
    return _model_is_nih_oss(classifier_model)


# ``--mode`` values.  ``classifier`` is the production routing chain;
# the two ``force-*`` modes bypass the classifier and tier selector to
# pin every request at one tier (all-strong / all-weak baselines).
MODE_CLASSIFIER = "classifier"
MODE_FORCE_STRONG = "force-strong"
MODE_FORCE_WEAK = "force-weak"
_MODES = (MODE_CLASSIFIER, MODE_FORCE_STRONG, MODE_FORCE_WEAK)


def _parse_backend_format(value: str) -> BackendFormat:
    # The Rust ``BackendFormat`` enum doesn't expose ``__iter__`` to Python,
    # so we hardcode the supported variants here. Updates required if the
    # Rust side adds new formats.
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
    profile: LLMClassifierProfile,
    classifier_model: str,
    classifier_api_key: str,
    classifier_base_url: str,
    classifier_timeout_s: float,
    classifier_min_confidence: float,
    classifier_fail_open: bool,
    classifier_recent_turn_window: int,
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
    extra_request_processors: list[RequestProcessor] | None = None,
    extra_response_processors: list[ResponseProcessor] | None = None,
) -> Switchyard:
    """Hand-assemble the routing chain for the chosen ``mode``.

    Modes:
      * ``classifier`` — full chain: classifier -> tier selector ->
        deterministic backend.  The classifier picks the tier each
        request.
      * ``force-strong`` / ``force-weak`` — bypass the classifier
        and tier selector entirely; a single
        :class:`FixedTierRequestProcessor` stamps the tier label
        upstream of the deterministic backend.  No LLM classifier
        call, no classifier token spend, sub-millisecond routing
        overhead.  Use for all-strong / all-weak baselines in a
        sequential comparison.

    No recipe for this yet (the module is ``experimental``), so the
    benchmark script wires it directly the same way a downstream
    integrator would.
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

    # Wrap each per-tier Rust-native backend with StatsLlmBackend so
    # per-model token / latency / cost accounting rolls up through the
    # shared accumulator. The deterministic backend itself stays
    # transparent for stats; it's just a tier dispatcher.
    backend = DeterministicRoutingLLMBackend(
        tiers={
            TIER_STRONG: (
                StatsLlmBackend(build_native_backend(strong_target), stats),
                strong_model,
            ),
            TIER_WEAK: (
                StatsLlmBackend(build_native_backend(weak_target), stats),
                weak_model,
            ),
        },
        default_tier=TIER_STRONG,
    )

    if mode in (MODE_FORCE_STRONG, MODE_FORCE_WEAK):
        forced_tier = TIER_STRONG if mode == MODE_FORCE_STRONG else TIER_WEAK
        request_processors: list[RequestProcessor] = [
            StatsRequestProcessor(),
            *(extra_request_processors or []),
            FixedTierRequestProcessor(forced_tier),
        ]
    elif mode == MODE_CLASSIFIER:
        classifier_config = profile.make_classifier_config(
            model=classifier_model,
            api_key=classifier_api_key,
            base_url=classifier_base_url,
            timeout_s=classifier_timeout_s,
            fail_open=classifier_fail_open,
            recent_turn_window=classifier_recent_turn_window,
            # Same benchmarking-gateway header the strong/weak tiers get
            # via :func:`_target_extra_headers_for`, gated on the same
            # OSS-provider allowlist (the header breaks Bedrock-Anthropic
            # — see :func:`_target_extra_headers_for` docstring). The
            # classifier's client doesn't go through ``LlmTarget`` so
            # this dispatch has to happen explicitly here.
            extra_headers=_target_extra_headers_for(classifier_model),
            # Auto-detect: library default is ``True`` (right for the
            # DeepSeek-Flash typical case); override to ``False`` when
            # the classifier model is a vendor-proxy id (Bedrock-Opus
            # 400s on the unknown ``chat_template_kwargs`` field).
            # Mirror of the planner benchmark's
            # :func:`_planner_needs_disable_reasoning`.
            disable_reasoning=_classifier_needs_disable_reasoning(classifier_model),
        )
        classifier = LLMClassifierRequestProcessor(
            classifier_config,
            signal_schema=profile.signal_schema,
            # Classifier-spend bucket rolls into the same accumulator,
            # so ``/v1/routing/stats`` shows separate ``classifier`` +
            # backend ``models`` blocks and the top-level
            # ``cost_estimate.total_cost`` sums both.
            stats_accumulator=stats,
        )
        tier_selector = SignalTierSelectorRequestProcessor(
            profile.make_tier_selector_config(min_confidence=classifier_min_confidence),
        )
        request_processors = [
            StatsRequestProcessor(),
            *(extra_request_processors or []),
            classifier,
            tier_selector,
        ]
    else:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of "
            f"{[MODE_CLASSIFIER, MODE_FORCE_STRONG, MODE_FORCE_WEAK]}",
        )

    return Switchyard(
        request_processors=request_processors,
        backend=backend,
        response_processors=[
            StatsResponseProcessor(stats),
            *(extra_response_processors or []),
        ],
        translator=TranslationEngine(),
    )


_PROFILE_FACTORIES = {
    "general": LLMClassifierPresets.general_2_tier,
    "coding_agent": LLMClassifierPresets.coding_agent_2_tier,
    "openclaw": LLMClassifierPresets.openclaw_2_tier,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    # --- Mode --------------------------------------------------------
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default=MODE_CLASSIFIER,
        help=(
            "Routing mode: 'classifier' (default, real LLM classifier "
            "picks the tier per request); 'force-strong' or 'force-weak' "
            "(bypass the classifier entirely and pin every request to "
            "one tier). The 'force-*' modes are for all-strong / all-weak "
            "baseline runs in a sequential comparison and incur no "
            "classifier token spend or wall-time tax."
        ),
    )

    # --- Profile -----------------------------------------------------
    parser.add_argument(
        "--profile",
        choices=sorted(_PROFILE_FACTORIES),
        default="coding_agent",
        help=(
            "Classifier profile (ignored when --mode is 'force-strong' or "
            "'force-weak'): 'coding_agent' (default; Claude Code / Codex / "
            "Cursor / TB-Lite terminus-2, SIMPLE+MEDIUM->weak with "
            "tool-planning escalation + LLM alignment bump), 'general' "
            "(mixed-traffic conservative, SIMPLE->weak), or 'openclaw' "
            "(OpenClaw personal-assistant channels — Telegram / Discord / "
            "Slack / iMessage / WhatsApp, SIMPLE+MEDIUM->weak). Each "
            "profile bundles a matching classifier system prompt and JSON "
            "schema."
        ),
    )

    # --- Backend (strong + weak) -------------------------------------
    parser.add_argument(
        "--strong-model",
        default="aws/anthropic/bedrock-claude-opus-4-7",
        help=(
            "Strong/expensive tier model id. The classifier's MEDIUM, "
            "COMPLEX, and REASONING tiers all route here. Pass the model "
            "id exactly as the upstream expects — no LiteLLM-style "
            "``openai/`` prefix."
        ),
    )
    parser.add_argument(
        "--weak-model",
        default="nvidia/deepseek-ai/evals-deepseek-v4-pro",
        help=(
            "Weak/cheap tier model id (classifier's SIMPLE tier). "
            "Default ``nvidia/deepseek-ai/evals-deepseek-v4-pro`` — the "
            "benchmarking-gateway variant of V4 Pro on NVIDIA Inference "
            "Hub. 1.6T/49B-MoE with a 1M-token context window and a "
            "deep cache-hit discount (~99% off). The ``evals-`` prefix "
            "routes through Hub's benchmarking gateway (paired with "
            "``X-Inference-Priority: batch`` set automatically on this "
            "tier) which bypasses the regular gateway's 6-min timeout — "
            "without that, V4-class models 504 under benchmark "
            "concurrency. Same per-token pricing as the non-evals "
            "variant; same model weights."
        ),
    )
    parser.add_argument(
        "--strong-backend-format",
        type=_parse_backend_format,
        default=BackendFormat.OPENAI,
        help=(
            "Wire format for the strong tier: 'openai' (Chat Completions) "
            "or 'anthropic' (/v1/messages). Use 'anthropic' for Opus 4.7 "
            "on Bedrock to get adaptive thinking working."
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
        help="OpenAI-compatible upstream base URL for both tiers + classifier.",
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
        help=(
            "Env var holding the upstream API key (shared by both tiers + "
            "classifier unless overridden). Use OPENAI_API_KEY, "
            "ANTHROPIC_API_KEY, etc. as appropriate."
        ),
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
            "Per-request HTTP timeout (seconds) for both tier backends. "
            "Default 600s — TB agent calls can be long-running."
        ),
    )

    # --- Classifier --------------------------------------------------
    parser.add_argument(
        "--classifier-model",
        default="nvidia/deepseek-ai/deepseek-v4-flash",
        help=(
            "Model id for the classifier LLM. Should be cheap + fast — "
            "every inbound request burns one classifier call. Must "
            "support response_format={'type': 'json_object'}. Default "
            "``nvidia/deepseek-ai/deepseek-v4-flash`` — 284B/13B-MoE with "
            "a 1M-token context window and a ~98% cache-hit discount, so "
            "long agent-loop prompts don't get truncated or charged at "
            "premium rates. Don't use Opus here."
        ),
    )
    parser.add_argument(
        "--classifier-base-url",
        default=None,
        help=(
            "Override base URL for the classifier (defaults to "
            "--base-url). Use a dedicated endpoint if you don't want "
            "classifier calls competing with backend calls for capacity."
        ),
    )
    parser.add_argument(
        "--classifier-api-key-env",
        default=None,
        help="Override env var name for the classifier (defaults to --api-key-env).",
    )
    parser.add_argument(
        "--classifier-timeout-s",
        type=float,
        default=30.0,
        help="Per-call timeout (seconds) for the classifier LLM. Default 30s.",
    )
    parser.add_argument(
        "--classifier-min-confidence",
        type=float,
        default=0.0,
        help=(
            "Below this signal confidence the tier selector falls back to "
            "the default tier (strong). Default 0.0 disables the floor — "
            "every non-abstain classification is honored verbatim."
        ),
    )
    parser.add_argument(
        "--classifier-fail-closed",
        action="store_true",
        help=(
            "By default the classifier fails open (a classifier error "
            "stamps abstain signals and routes to the default tier). "
            "Pass this flag to surface classifier errors to the client "
            "as 5xx — only useful in test / strict environments."
        ),
    )
    parser.add_argument(
        "--classifier-recent-turn-window",
        type=int,
        default=4,
        help=(
            "Number of trailing assistant/tool/user messages the "
            "classifier sees in addition to the system + first-user "
            "anchors. 0 = historical 'last user only' slice (smaller "
            "prompt, classifier blind to recent agent activity). 4 = "
            "good default for long-context classifiers (DeepSeek V4 "
            "Flash 1M, GPT-5.2 1M) on agent-loop traffic — catches "
            "last assistant turn + tool result + current user msg. "
            "Cache-friendly: each turn appends to a stable prefix the "
            "upstream prompt-caches, so the extra tokens cost ~2% of "
            "list price on cache-discounted backends."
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
    _add_intake_args(parser)

    args = parser.parse_args(argv)
    request_processors, response_processors = _resolve_intake_processors(args)

    # Resolve credentials.  Skipping --strong-api-key-env / --weak-* /
    # --classifier-* falls back to the shared --api-key-env.
    backend_key_env = args.api_key_env
    if not os.environ.get(backend_key_env):
        print(
            f"ERROR: environment variable {backend_key_env} is not set.",
            file=sys.stderr,
        )
        return 1

    strong_key_env = args.strong_api_key_env or backend_key_env
    weak_key_env = args.weak_api_key_env or backend_key_env
    classifier_key_env = args.classifier_api_key_env or backend_key_env
    for env in {strong_key_env, weak_key_env, classifier_key_env}:
        if not os.environ.get(env):
            print(
                f"ERROR: environment variable {env} is not set.",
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
        classifier_api_key=os.environ[classifier_key_env],
        classifier_base_url=args.classifier_base_url or args.base_url,
        classifier_timeout_s=args.classifier_timeout_s,
        classifier_min_confidence=args.classifier_min_confidence,
        classifier_fail_open=not args.classifier_fail_closed,
        classifier_recent_turn_window=args.classifier_recent_turn_window,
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
        extra_request_processors=request_processors,
        extra_response_processors=response_processors,
    )

    mapping_str = ", ".join(
        f"{tier.value.upper()}->{label}" for tier, label in profile.tier_mapping.items()
    )

    print("Switchyard LLM-classifier routing server")
    print(f"  Mode:        {args.mode}")
    if args.mode == MODE_CLASSIFIER:
        print(f"  Profile:     {profile.name} (schema={profile.signal_schema.__name__})")
        print(
            f"  Classifier:  {args.classifier_model} @ "
            f"{args.classifier_base_url or args.base_url}",
        )
    else:
        forced_tier = TIER_STRONG if args.mode == MODE_FORCE_STRONG else TIER_WEAK
        print(f"  Forced tier: {forced_tier} (classifier + tier selector bypassed)")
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
    if args.mode == MODE_CLASSIFIER:
        print(f"  Mapping:     {mapping_str}")
        print(
            f"  Min confidence: {args.classifier_min_confidence:.2f} "
            f"(fallback tier: {profile.default_tier})",
        )
    print(f"  Binding: http://{args.host}:{args.port}")
    if args.intake_enabled:
        print("  Intake:  enabled")

    uvicorn.run(
        build_switchyard_app(switchyard),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
