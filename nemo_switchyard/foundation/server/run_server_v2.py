#!/usr/bin/env python3
"""Unified CLI entry point for the V2 (``SwitchyardV2``) server.

Subcommands:
    passthrough     Direct proxy to a single OpenAI-compatible backend.
    random-routing  Weighted-coin strong/weak routing for benchmarks
                    (TerminalBench, PinchBench, SWE-bench).
    launch claude   One-command UX — start a passthrough or random-routing
                    proxy and spawn Claude Code against it in the same
                    terminal.
    launch codex    One-command UX — start a passthrough proxy and spawn
                    OpenAI Codex CLI against it in the same terminal.

Examples::

    nemo-switchyard-v2 passthrough --port 4000 --api-key sk-...
    nemo-switchyard-v2 passthrough --inbound anthropic --base-url https://...
    nemo-switchyard-v2 random-routing \\
        --strong-model openai/openai/openai/gpt-5.2 \\
        --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \\
        --strong-probability 0.5 --port 4000
    nemo-switchyard-v2 random-routing \\
        --preset opus_nemotron_super --strong-probability 0.5 --port 4000
    nemo-switchyard-v2 launch claude --model nvidia/moonshotai/kimi-k2.5
    nemo-switchyard-v2 launch claude --preset opus_kimi --strong-probability 0.5
    nemo-switchyard-v2 launch codex --model nvidia/moonshotai/kimi-k2.5

V2 is intentionally lean — each subcommand delegates to
:class:`SwitchyardV2Recipes`, which owns chain assembly.  Shared CLI
plumbing (arg parsing, secrets loading, credential resolution, final
server wire-up) lives in :mod:`.server_util` (same package) and is
reused unchanged from the V1 entry point.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping

from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.infra.recipes import SwitchyardV2Recipes
from nemo_switchyard.foundation.server.server_util import (
    add_common_args,
    add_transport_args,
    build_and_serve,
    load_secrets,
    resolve_config_with_secrets,
    resolve_credentials_from_env,
)
from nemo_switchyard.foundation.usage_cases.random_routing import (
    BackendFormat,
    RandomRoutingConfig,
    RandomRoutingPresets,
    RandomRoutingTier,
)

logger = logging.getLogger(__name__)

# ``none`` (sentinel for "tuning.reasoning_effort=None passthrough") plus
# every wire value on :class:`ReasoningEffort`.  Shared by both tier flags
# so adding a new :class:`ReasoningEffort` value surfaces in both CLI
# surfaces automatically.
_REASONING_EFFORT_CHOICES: list[str] = ["none", *(e.value for e in ReasoningEffort)]


def _parse_reasoning_effort(value: str) -> ReasoningEffort | None:
    """Map a CLI string to a :class:`ReasoningEffort` or ``None``.

    ``"none"`` means "passthrough" — the tuning layer won't touch the
    body's reasoning fields.  Any other value must match a
    :class:`ReasoningEffort` wire value (``disabled`` / ``low`` /
    ``medium`` / ``high`` / ``xhigh`` / ``max``).
    """
    if value == "none":
        return None
    return ReasoningEffort(value)


# ---------------------------------------------------------------------------
# Subcommand: passthrough
# ---------------------------------------------------------------------------


def _cmd_passthrough(args: argparse.Namespace) -> None:
    """Direct proxy to a single OpenAI-compatible backend via ``SwitchyardV2``."""
    inbound = args.inbound or "openai"
    check_anthropic = inbound in ("anthropic", "both")
    api_key, base_url = resolve_credentials_from_env(
        args, check_anthropic=check_anthropic,
    )

    # Fall back to secrets.json for port + credentials (mirrors V1 behavior).
    secrets = load_secrets()
    if secrets:
        first_provider: Mapping[str, object] = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            api_key_value = first_provider.get("api_key")
            if api_key is None and isinstance(api_key_value, str):
                api_key = api_key_value
            base_url_value = first_provider.get("base_url")
            if base_url is None and isinstance(base_url_value, str):
                base_url = base_url_value
        server_section = secrets.get("server", {})
        if args.port is None and isinstance(server_section, dict):
            port_value = server_section.get("port")
            if isinstance(port_value, (int, str)):
                args.port = int(port_value)

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key, an appropriate env var, "
            "or add secrets/secrets.json."
        )

    switchyard = SwitchyardV2Recipes.passthrough_recipe(
        api_key=api_key,
        base_url=base_url,
        timeout=args.timeout,
    )

    logger.info(
        "SwitchyardV2 passthrough: inbound=%s, base_url=%s",
        inbound, base_url or "<default>",
    )

    build_and_serve(args, switchyard, inbound_default="openai")


# ---------------------------------------------------------------------------
# Subcommand: random-routing
# ---------------------------------------------------------------------------


def _build_random_routing_tier(
    *,
    label: str,
    model: str,
    backend_format: str,
    tier_api_key: str | None,
    tier_api_base: str | None,
    shared_api_key: str | None,
    shared_api_base: str | None,
    max_output_tokens: int | None,
    reasoning_effort: str,
    timeout: float | None,
) -> RandomRoutingTier:
    """Assemble one :class:`RandomRoutingTier` from CLI flags.

    Per-tier ``--{strong,weak}-api-{key,base}`` win; empty tier overrides
    fall through to the shared ``--api-key`` / ``--base-url`` resolved
    via :func:`resolve_config_with_secrets`.  The ``label`` argument is
    only used for log messages.
    """
    effective_key = tier_api_key or shared_api_key
    effective_base = tier_api_base or shared_api_base
    tuning = LLMBackendTuning(
        max_output_tokens=max_output_tokens,
        reasoning_effort=_parse_reasoning_effort(reasoning_effort),
    )
    logger.info(
        "SwitchyardV2 random-routing %s tier: model=%s format=%s base_url=%s "
        "max_output_tokens=%s reasoning_effort=%s",
        label, model, backend_format, effective_base or "<default>",
        max_output_tokens, reasoning_effort,
    )
    return RandomRoutingTier(
        model=model,
        backend_format=BackendFormat(backend_format),
        api_key=effective_key,
        base_url=effective_base,
        timeout=timeout,
        tuning=tuning,
    )


def _build_preset_config(
    args: argparse.Namespace,
    shared_api_key: str | None,
    shared_api_base: str | None,
) -> RandomRoutingConfig:
    """Build a :class:`RandomRoutingConfig` from ``--preset`` + shared creds.

    Presets are strict — only :attr:`RandomRoutingPresets.RECIPES` ids
    are accepted, model/format/tuning are fixed per preset, and
    callers only tune ``api_key`` / ``base_url`` / ``strong_probability``.
    Other tier-level flags (``--strong-model``, ``--weak-backend-format``,
    per-tier tuning, per-tier creds) are rejected with a clear error
    so silent overrides can't desync the preset's identity.
    """
    # Every one of these flags is per-tier-specific.  None of them
    # apply when a preset is the source of truth for the model pair,
    # backend format, and tuning — accepting them would silently let
    # callers contradict the preset's invariants.  Map ``arg_name ->
    # pretty_flag`` so the error message quotes the exact flag.
    conflicting = {
        "strong_model": "--strong-model",
        "weak_model": "--weak-model",
        "strong_api_key": "--strong-api-key",
        "strong_api_base": "--strong-api-base",
        "weak_api_key": "--weak-api-key",
        "weak_api_base": "--weak-api-base",
    }
    violated = [flag for arg, flag in conflicting.items() if getattr(args, arg)]
    if violated:
        raise SystemExit(
            f"--preset {args.preset!r} locks the model pair + per-tier "
            f"tuning; cannot combine with: {', '.join(violated)}. "
            f"Drop --preset to configure tiers manually, or drop the "
            f"conflicting flags to keep the preset's defaults."
        )

    factory = RandomRoutingPresets.get(args.preset)
    # ``base_url`` is only forwarded when the shared credential
    # resolution produced a non-empty value.  Omitting it lets each
    # preset's declared default (currently NVIDIA Inference Hub) take
    # over — that keeps the canonical URL in exactly one place
    # (``random_routing_presets.py``) instead of duplicated here.
    if shared_api_base:
        config = factory(
            api_key=shared_api_key,
            base_url=shared_api_base,
            strong_probability=args.strong_probability,
        )
    else:
        config = factory(
            api_key=shared_api_key,
            strong_probability=args.strong_probability,
        )
    # Stats toggle is preset-agnostic — rebuild with the CLI's
    # --disable-stats verdict applied since the preset factories use
    # the :class:`RandomRoutingConfig` default (enabled).
    if args.disable_stats:
        config = RandomRoutingConfig(
            strong=config.strong,
            weak=config.weak,
            strong_probability=config.strong_probability,
            enable_stats=False,
        )
    logger.info(
        "SwitchyardV2 random-routing preset=%s strong=%s weak=%s",
        args.preset, config.strong.model, config.weak.model,
    )
    return config


def _cmd_random_routing(args: argparse.Namespace) -> None:
    """Weighted-coin routing between two tiers via ``SwitchyardV2``.

    V2 counterpart to V1's ``nemo-switchyard routellm --router-type
    random`` flow.  Uses :class:`RandomRoutingLLMBackend` — no RouteLLM
    Controller, no HuggingFace download, no LiteLLM client pool.

    Two configuration paths:

    * ``--preset <id>`` — pick a shipping model pair from
      :class:`RandomRoutingPresets` (``opus_nemotron_super``,
      ``gpt5_nemotron_super``, ``opus_kimi``, …).  Model identities
      and per-tier tuning are fixed by the preset; callers only tune
      ``--api-key`` / ``--base-url`` / ``--strong-probability``.
    * ``--strong-model`` + ``--weak-model`` — manual tier assembly with
      full control over every per-tier knob.

    Each request rolls ``rng.random() < strong_probability``; on hit the
    strong tier's backend handles the call, otherwise the weak tier.
    Per-tier token usage flows into ``/v1/routing/stats`` automatically
    (unless ``--disable-stats`` is set).
    """
    # ``resolve_config_with_secrets`` expects ``args.api_base`` and
    # ``args.api_key`` — the common-args helper registers ``--base-url``,
    # so mirror it onto ``api_base`` before resolving.  Keeps V1's
    # credential waterfall (CLI → env → secrets.json) intact.
    args.api_base = getattr(args, "base_url", None)
    shared_api_key, shared_api_base = resolve_config_with_secrets(
        args,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
        base_url_env_vars=("NVIDIA_BASE_URL", "OPENAI_BASE_URL"),
        secrets_section_priority=("nvidia",),
    )

    if args.preset:
        if not shared_api_key:
            logger.warning(
                "No shared API key resolved for --preset %s. Set --api-key, "
                "NVIDIA_API_KEY, OPENAI_API_KEY, or add secrets/secrets.json.",
                args.preset,
            )
        config = _build_preset_config(args, shared_api_key, shared_api_base)
    else:
        if args.strong_model is None or args.weak_model is None:
            raise SystemExit(
                "random-routing requires either --preset or both "
                "--strong-model and --weak-model."
            )
        if not shared_api_key and not (args.strong_api_key and args.weak_api_key):
            logger.warning(
                "No shared API key resolved. Set --api-key, NVIDIA_API_KEY, "
                "OPENAI_API_KEY, add secrets/secrets.json, or set per-tier "
                "--strong-api-key / --weak-api-key.",
            )

        strong_tier = _build_random_routing_tier(
            label="strong",
            model=args.strong_model,
            backend_format=args.strong_backend_format,
            tier_api_key=args.strong_api_key,
            tier_api_base=args.strong_api_base,
            shared_api_key=shared_api_key,
            shared_api_base=shared_api_base,
            max_output_tokens=args.strong_max_output_tokens,
            reasoning_effort=args.strong_reasoning_effort,
            timeout=args.timeout,
        )
        weak_tier = _build_random_routing_tier(
            label="weak",
            model=args.weak_model,
            backend_format=args.weak_backend_format,
            tier_api_key=args.weak_api_key,
            tier_api_base=args.weak_api_base,
            shared_api_key=shared_api_key,
            shared_api_base=shared_api_base,
            max_output_tokens=args.weak_max_output_tokens,
            reasoning_effort=args.weak_reasoning_effort,
            timeout=args.timeout,
        )
        # ``RandomRoutingConfig.__post_init__`` raises ``ValueError`` on
        # out-of-range ``strong_probability``; let that surface naturally
        # as a CLI-time failure.
        config = RandomRoutingConfig(
            strong=strong_tier,
            weak=weak_tier,
            strong_probability=args.strong_probability,
            enable_stats=not args.disable_stats,
        )

    # ``args.preset`` is truthy only on the preset CLI path; raw-flag
    # invocations leave it ``None`` so ``_server_config.preset`` in
    # saved stats.json reflects that accurately.
    switchyard = SwitchyardV2Recipes.random_routing_recipe(
        config, preset=args.preset or None,
    )

    logger.info(
        "SwitchyardV2 random-routing: strong=%s weak=%s p_strong=%.3f stats=%s",
        config.strong.model, config.weak.model,
        config.strong_probability,
        "off" if args.disable_stats else "on",
    )

    # ``random-routing`` is wire-format-agnostic — each picked tier's
    # inner backend owns its own translation via
    # :class:`ChatRequestTranslationEngine`, so mounting every inbound
    # endpoint adds zero per-request cost and makes the server useful
    # for OpenAI Chat, OpenAI Responses, and Anthropic Messages
    # clients simultaneously.  Most practical deployments (Claude Code
    # routing, PinchBench-via-openclaw, SWE-bench-via-Harbor) speak
    # Anthropic Messages, so defaulting to "openai" would silently
    # 404 ``/v1/messages`` and make the preset path feel broken.
    # Callers who want a restricted surface can still pass
    # ``--inbound openai`` / ``--inbound anthropic`` explicitly.
    build_and_serve(args, switchyard, inbound_default="both")


# ---------------------------------------------------------------------------
# Subcommand: launch claude
# ---------------------------------------------------------------------------


_DEFAULT_INFERENCE_HUB_BASE_URL = "https://inference-api.nvidia.com/v1"


def _cmd_launch_claude(args: argparse.Namespace) -> None:
    """One-command UX: start a V2 proxy and spawn ``claude`` against it.

    Two modes selected by mutually-exclusive flags:

    * ``--model``  → single-model passthrough (the original UX).  Each
      ``/v1/messages`` request has its model rewritten to ``--model``
      and forwarded to ``--base-url`` through the probe-selected
      native / translated chain.
    * ``--preset`` → random routing via a named
      :class:`RandomRoutingPresets` pair (e.g. ``opus_kimi``).  Each
      request rolls a weighted coin inside the
      :class:`RandomRoutingLLMBackend`; the picked tier decides the
      model and wire format per request.  ``--strong-probability``
      tunes the coin bias (default 0.5).

    Other tier-level flags (``--strong-model`` / ``--weak-model`` +
    per-tier tuning) intentionally aren't exposed here — callers who
    need that surface should use the standalone
    ``random-routing`` subcommand and launch ``claude`` themselves
    with ``ANTHROPIC_BASE_URL`` pointed at the long-running server.
    """
    from nemo_switchyard.foundation.server.launch_claude import (
        launch_claude,
        launch_claude_random_routing,
    )

    # ---- Mutual exclusion ---------------------------------------------
    # argparse can't express "exactly one of --model / --preset" nicely
    # when both are optional, so the check lives here.  Doing it before
    # credential resolution keeps the error loud and fast for users who
    # type the wrong flag combo on a machine without NVIDIA_API_KEY.
    if args.model and args.preset:
        raise SystemExit(
            "launch claude: --model and --preset are mutually exclusive. "
            "Use --model <name> for single-model passthrough, or "
            "--preset <id> for random routing."
        )
    if not args.model and not args.preset:
        raise SystemExit(
            "launch claude: requires either --model <name> for passthrough "
            f"or --preset <id> for random routing (presets: "
            f"{', '.join(RandomRoutingPresets.RECIPES)})."
        )

    # Inference Hub API keys live under NVIDIA_API_KEY in practice; fall
    # back to OPENAI_API_KEY (and ANTHROPIC_API_KEY for completeness).
    # ``api_base`` is the legacy arg name ``resolve_config_with_secrets``
    # expects; map it from ``--base-url``.
    args.api_base = args.base_url
    api_key, base_url = resolve_config_with_secrets(
        args,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"),
        base_url_env_vars=("NVIDIA_BASE_URL", "OPENAI_BASE_URL"),
        secrets_section_priority=("nvidia",),
    )

    if not api_key:
        logger.warning(
            "No API key resolved. Set --api-key, NVIDIA_API_KEY, OPENAI_API_KEY, "
            "or add secrets/secrets.json. Using 'dummy' as placeholder.",
        )
        api_key = "dummy"

    # ``argparse.REMAINDER`` keeps the ``--`` sentinel itself in the list, so
    # ``nemo-switchyard-v2 launch claude ... -- --version`` yields
    # ``['--', '--version']``. Strip the leading ``--`` before forwarding —
    # some CLI tools treat a bare ``--`` as a meaningful argument.
    claude_args = args.claude_args or []
    if claude_args and claude_args[0] == "--":
        claude_args = claude_args[1:]

    # -------------------- Passthrough path ----------------------------
    if args.model:
        resolved_base_url = base_url or _DEFAULT_INFERENCE_HUB_BASE_URL
        raise SystemExit(launch_claude(
            model=args.model,
            base_url=resolved_base_url,
            api_key=api_key,
            port=args.port,
            timeout=args.timeout,
            claude_args=claude_args,
        ))

    # -------------------- Random-routing path -------------------------
    # Mirrors ``_build_preset_config``: omit ``base_url`` when the
    # caller didn't supply one (env var / --base-url) so the preset's
    # declared default (currently NVIDIA Inference Hub) keeps the
    # canonical URL in one place.  Same handling for ``api_key`` — each
    # preset tolerates ``None`` and lets downstream backend construction
    # surface the credential miss.
    factory = RandomRoutingPresets.get(args.preset)
    if base_url:
        config = factory(
            api_key=api_key,
            base_url=base_url,
            strong_probability=args.strong_probability,
        )
    else:
        config = factory(
            api_key=api_key,
            strong_probability=args.strong_probability,
        )

    logger.info(
        "launch claude: random-routing preset=%s strong=%s weak=%s p_strong=%.3f",
        args.preset, config.strong.model, config.weak.model,
        config.strong_probability,
    )

    raise SystemExit(launch_claude_random_routing(
        config=config,
        port=args.port,
        claude_args=claude_args,
    ))


# ---------------------------------------------------------------------------
# Subcommand: launch codex
# ---------------------------------------------------------------------------


def _cmd_launch_codex(args: argparse.Namespace) -> None:
    """One-command UX: start a V2 proxy and spawn ``codex`` against it.

    Single-mode UX (passthrough only) — every ``/v1/responses`` request
    has its model rewritten to ``--model`` and forwarded to
    ``--base-url`` through the OpenAI translation chain.  Codex doesn't
    have a Claude-Code-style "official Anthropic backend" to fall through
    to, so the launch_claude probe / native-passthrough path doesn't
    apply here; the chain is always the OpenAI-translation chain.

    Random-routing presets aren't exposed on this subcommand today.
    Callers who need the random-routing surface should use the standalone
    ``random-routing`` subcommand and launch ``codex`` themselves with
    its provider config pointed at the long-running server.
    """
    from nemo_switchyard.foundation.server.launch_codex import launch_codex

    if not args.model:
        raise SystemExit(
            "launch codex: --model is required (e.g. "
            "--model nvidia/moonshotai/kimi-k2.5)."
        )

    # Inference Hub API keys live under NVIDIA_API_KEY in practice; fall
    # back to OPENAI_API_KEY.  ``api_base`` is the legacy arg name
    # ``resolve_config_with_secrets`` expects; map it from ``--base-url``.
    args.api_base = args.base_url
    api_key, base_url = resolve_config_with_secrets(
        args,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
        base_url_env_vars=("NVIDIA_BASE_URL", "OPENAI_BASE_URL"),
        secrets_section_priority=("nvidia",),
    )

    if not api_key:
        logger.warning(
            "No API key resolved. Set --api-key, NVIDIA_API_KEY, OPENAI_API_KEY, "
            "or add secrets/secrets.json. Using 'dummy' as placeholder.",
        )
        api_key = "dummy"

    # ``argparse.REMAINDER`` keeps the ``--`` sentinel in the list, so
    # ``nemo-switchyard-v2 launch codex ... -- exec "hi"`` yields
    # ``['--', 'exec', 'hi']``. Strip the leading ``--`` before forwarding.
    codex_args = args.codex_args or []
    if codex_args and codex_args[0] == "--":
        codex_args = codex_args[1:]

    resolved_base_url = base_url or _DEFAULT_INFERENCE_HUB_BASE_URL
    raise SystemExit(launch_codex(
        model=args.model,
        base_url=resolved_base_url,
        api_key=api_key,
        port=args.port,
        timeout=args.timeout,
        codex_args=codex_args,
    ))


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nemo-switchyard-v2",
        description="NemoSwitchyard V2 — chain-based LLM proxy server CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Server mode")

    # -- passthrough --
    pt = subparsers.add_parser(
        "passthrough",
        help="Direct proxy to a single OpenAI-compatible backend",
        description=(
            "Proxy requests to an OpenAI-compatible backend via the V2 "
            "chain. Serves OpenAI Chat Completions, OpenAI Responses, "
            "and Anthropic Messages inbound formats simultaneously — "
            "format translation happens inside the chain."
        ),
    )
    # V2's passthrough_recipe has no model override, so omit --model.
    add_common_args(pt, include_model=False)
    pt.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    pt.set_defaults(func=_cmd_passthrough)

    # -- random-routing --
    rr = subparsers.add_parser(
        "random-routing",
        help="Weighted-coin routing between a strong and a weak tier",
        description=(
            "Route each request to one of two tiers via a weighted coin "
            "toss (``rng.random() < strong_probability``).  V2 "
            "replacement for ``nemo-switchyard routellm --router-type "
            "random`` — no RouteLLM Controller, no HuggingFace download, "
            "no LiteLLM dependency.  Per-tier token usage is exposed at "
            "``GET /v1/routing/stats`` (disable with ``--disable-stats``). "
            "Serves OpenAI Chat Completions, OpenAI Responses, and "
            "Anthropic Messages inbound formats simultaneously.  Two "
            "configuration paths: ``--preset`` for a shipping model pair "
            "with opinionated tuning, or ``--strong-model`` + "
            "``--weak-model`` for full manual control."
        ),
    )
    rr.add_argument(
        "--preset", type=str, default=None,
        choices=RandomRoutingPresets.RECIPES,
        help=(
            "Named model-pair preset from RandomRoutingPresets.  Fixes "
            "strong/weak model, backend format, and per-tier tuning; "
            "only --api-key / --base-url / --strong-probability are "
            "tunable on top.  Mutually exclusive with --strong-model / "
            "--weak-model and per-tier overrides."
        ),
    )
    # Transport + shared-credential flags.  No ``--model`` because the
    # router rewrites ``body["model"]`` to the picked tier's model on
    # every request — a global override doesn't make sense here.
    add_transport_args(rr)
    rr.add_argument(
        "--api-key", type=str, default=None,
        help=(
            "Shared API key for both tiers (falls back to NVIDIA_API_KEY / "
            "OPENAI_API_KEY env vars or secrets.json).  Per-tier "
            "--strong-api-key / --weak-api-key win when set."
        ),
    )
    rr.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Shared base URL for both tiers (falls back to NVIDIA_BASE_URL "
            "/ OPENAI_BASE_URL env vars or secrets.json).  Per-tier "
            "--strong-api-base / --weak-api-base win when set."
        ),
    )
    rr.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds applied to both tiers' clients",
    )

    _backend_format_choices = [f.value for f in BackendFormat]

    # Strong tier.  Required unless ``--preset`` is set — enforced at
    # call time in :func:`_cmd_random_routing` so the preset path can
    # leave both flags unset without tripping argparse.
    rr.add_argument(
        "--strong-model", type=str, default=None,
        help=(
            "Strong-tier model name (written into body[\"model\"] on "
            "strong picks).  Required unless --preset is set."
        ),
    )
    rr.add_argument(
        "--strong-backend-format", type=str, default="openai",
        choices=_backend_format_choices,
        help=(
            "Wire format for the strong tier: 'openai' -> "
            "OpenAILLMBackend, 'anthropic' -> AnthropicNativeLLMBackend "
            "(default: openai)"
        ),
    )
    rr.add_argument(
        "--strong-api-key", type=str, default=None,
        help="Per-tier API-key override for the strong tier (defaults to --api-key)",
    )
    rr.add_argument(
        "--strong-api-base", type=str, default=None,
        help="Per-tier base-URL override for the strong tier (defaults to --base-url)",
    )
    rr.add_argument(
        "--strong-max-output-tokens", type=int, default=128000,
        help=(
            "max_tokens fallback injected when the client body has neither "
            "max_tokens nor max_completion_tokens (default: 128000)"
        ),
    )
    rr.add_argument(
        "--strong-reasoning-effort", type=str, default="high",
        choices=_REASONING_EFFORT_CHOICES,
        help=(
            "Reasoning-effort level for the strong tier: 'none' = "
            "passthrough (don't touch the body), other values map to "
            "ReasoningEffort.{DISABLED,LOW,MEDIUM,HIGH,XHIGH,MAX}. "
            "XHIGH/MAX are Anthropic-only.  Default 'high' because the "
            "proxy's primary workload is coding; the strong tier pays "
            "for extra thinking tokens, but the quality bump on "
            "multi-step debugging / refactors easily offsets it.  Drop "
            "to 'medium' for latency-sensitive runs, 'xhigh'/'max' when "
            "the strong tier is Claude Opus 4.6+ (default: high)"
        ),
    )

    # Weak tier.  Required unless ``--preset`` is set — see the matching
    # comment on ``--strong-model`` above.
    rr.add_argument(
        "--weak-model", type=str, default=None,
        help=(
            "Weak-tier model name (written into body[\"model\"] on weak "
            "picks).  Required unless --preset is set."
        ),
    )
    rr.add_argument(
        "--weak-backend-format", type=str, default="openai",
        choices=_backend_format_choices,
        help="Wire format for the weak tier (default: openai)",
    )
    rr.add_argument(
        "--weak-api-key", type=str, default=None,
        help="Per-tier API-key override for the weak tier (defaults to --api-key)",
    )
    rr.add_argument(
        "--weak-api-base", type=str, default=None,
        help="Per-tier base-URL override for the weak tier (defaults to --base-url)",
    )
    rr.add_argument(
        "--weak-max-output-tokens", type=int, default=128000,
        help="max_tokens fallback for the weak tier (default: 128000)",
    )
    rr.add_argument(
        "--weak-reasoning-effort", type=str, default="high",
        choices=_REASONING_EFFORT_CHOICES,
        help=(
            "Reasoning-effort level for the weak tier.  Default 'high' "
            "so the weak tier still gets quality reasoning on coding "
            "tasks — servers that ignore ``reasoning_effort`` (e.g. "
            "older NVIDIA NIM endpoints for Nemotron) drop it silently, "
            "so oversizing is safe.  Set to 'disabled' when the weak "
            "tier is a cost-minimized non-reasoning model and you want "
            "to strip any ``reasoning_effort`` the client sent "
            "(default: high)"
        ),
    )

    # Routing knob + stats toggle.
    rr.add_argument(
        "--strong-probability", type=float, default=0.5,
        help=(
            "Probability of routing a request to the strong tier, in "
            "[0.0, 1.0].  0.0 = always weak, 1.0 = always strong, 0.5 = "
            "balanced (default).  Polarity is inverted vs V1's "
            "--threshold: to port a V1 config, use "
            "``strong_probability = 1.0 - v1_threshold``."
        ),
    )
    rr.add_argument(
        "--disable-stats", action="store_true",
        help=(
            "Disable /v1/routing/stats and skip per-tier token recording "
            "on the hot path.  Off by default."
        ),
    )
    rr.set_defaults(func=_cmd_random_routing)

    # -- launch --
    launch = subparsers.add_parser(
        "launch",
        help="Start proxy + spawn a CLI tool in one command (ollama-style UX)",
        description=(
            "Start a proxy and spawn a CLI tool pointed at it in the same "
            "terminal, tear it down when the tool exits."
        ),
    )
    launch_sub = launch.add_subparsers(dest="launch_target", help="Tool to launch")

    # -- launch claude --
    lc = launch_sub.add_parser(
        "claude",
        help="Launch Claude Code with a V2 proxy (one terminal, one command)",
        description=(
            "Starts a V2 proxy on an auto-picked free local port, then "
            "spawns `claude` with ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN, "
            "and ANTHROPIC_MODEL preset (ollama-style).  Proxy shuts down "
            "when claude exits.\n\n"
            "Two modes (exactly one required):\n"
            "  --model X   single-model passthrough — every request is "
            "rewritten to model=X and forwarded to --base-url.\n"
            "  --preset X  random routing via a named strong/weak preset "
            "(e.g. opus_kimi) — each request rolls a weighted coin "
            "(--strong-probability) between the preset's strong and weak "
            "tiers.  Model identity and per-tier tuning come from the "
            "preset; callers only vary --api-key / --base-url / "
            "--strong-probability."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ``--model`` and ``--preset`` are mutually exclusive but neither is
    # argparse-required: the ``launch claude --help`` path should show
    # both options side-by-side.  Exact-one-of validation lives in
    # :func:`_cmd_launch_claude` so the error can quote the user's flag
    # combo.
    lc.add_argument(
        "--model", type=str, default=None,
        help=(
            "Passthrough mode: model name on the backend "
            "(e.g. nvidia/moonshotai/kimi-k2.5).  Mutually exclusive "
            "with --preset."
        ),
    )
    lc.add_argument(
        "--preset", type=str, default=None,
        choices=RandomRoutingPresets.RECIPES,
        help=(
            "Random-routing mode: named strong/weak preset from "
            "RandomRoutingPresets.  Mutually exclusive with --model."
        ),
    )
    lc.add_argument(
        "--strong-probability", type=float, default=0.5,
        help=(
            "Random-routing mode: probability of picking the strong "
            "tier, in [0.0, 1.0].  Ignored when --model is used "
            "(default: 0.5)."
        ),
    )
    lc.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Backend base URL (default: "
            f"{_DEFAULT_INFERENCE_HUB_BASE_URL}, or NVIDIA_BASE_URL / "
            "OPENAI_BASE_URL env var).  For --preset, omitting this "
            "lets the preset's declared default win."
        ),
    )
    lc.add_argument(
        "--api-key", type=str, default=None,
        help="API key (falls back to NVIDIA_API_KEY, OPENAI_API_KEY, secrets.json)",
    )
    lc.add_argument(
        "--port", type=int, default=None,
        help="Proxy port (default: auto-pick free port)",
    )
    lc.add_argument(
        "--timeout", type=float, default=None,
        help=(
            "Request timeout in seconds for the backend LLM client "
            "(passthrough mode only; presets use their own default)"
        ),
    )
    lc.add_argument(
        "claude_args", nargs=argparse.REMAINDER,
        help="Args forwarded to claude (prefix with `--`, e.g. `-- --version`)",
    )
    lc.set_defaults(func=_cmd_launch_claude)

    # -- launch codex --
    cx = launch_sub.add_parser(
        "codex",
        help="Launch OpenAI Codex CLI with a V2 proxy (one terminal, one command)",
        description=(
            "Starts a V2 proxy on an auto-picked free local port, then "
            "spawns `codex` with a transient `switchyard` provider injected "
            "via repeated `-c` flags (no edits to ~/.codex/config.toml).\n\n"
            "Codex talks to the proxy via OpenAI Responses API "
            "(/v1/responses); the chain translates that to OpenAI Chat "
            "Completions for the upstream backend.  Proxy shuts down when "
            "codex exits.\n\n"
            "Single-mode UX (passthrough only): every request is rewritten "
            "to model=X and forwarded to --base-url.  Random-routing isn't "
            "wired in here yet — use the standalone `random-routing` "
            "subcommand if you need it."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cx.add_argument(
        "--model", type=str, default=None,
        help=(
            "Model name on the backend (e.g. nvidia/moonshotai/kimi-k2.5). "
            "Required."
        ),
    )
    cx.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Backend base URL (default: "
            f"{_DEFAULT_INFERENCE_HUB_BASE_URL}, or NVIDIA_BASE_URL / "
            "OPENAI_BASE_URL env var)."
        ),
    )
    cx.add_argument(
        "--api-key", type=str, default=None,
        help="API key (falls back to NVIDIA_API_KEY, OPENAI_API_KEY, secrets.json)",
    )
    cx.add_argument(
        "--port", type=int, default=None,
        help="Proxy port (default: auto-pick free port)",
    )
    cx.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    cx.add_argument(
        "codex_args", nargs=argparse.REMAINDER,
        help="Args forwarded to codex (prefix with `--`, e.g. `-- exec \"hi\"`)",
    )
    cx.set_defaults(func=_cmd_launch_codex)

    def _launch_help(args: argparse.Namespace) -> None:  # noqa: ARG001
        launch.print_help()
        raise SystemExit(1)
    launch.set_defaults(func=_launch_help)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """V2 NemoSwitchyard server CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = _build_parser()
    args = parser.parse_args()

    if not hasattr(args, "func"):
        parser.print_help()
        raise SystemExit(1)

    args.func(args)


if __name__ == "__main__":
    main()
