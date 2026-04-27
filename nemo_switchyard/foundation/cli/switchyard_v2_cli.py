#!/usr/bin/env python3
"""Unified CLI entry point for the V2 (``SwitchyardV2``) server.

Exposed as the ``nemo-switchyard`` console script — V2 is the default
stack; the legacy V1 CLI lives under ``nemo-switchyard-v1`` for
subcommands that haven't been ported yet.

Subcommands:
    passthrough     Direct proxy to a single OpenAI-compatible backend.
    random-routing  Weighted-coin strong/weak routing for benchmarks
                    (TerminalBench, PinchBench, SWE-bench).
    launch claude   One-command UX — start a passthrough or random-routing
                    proxy and spawn Claude Code against it in the same
                    terminal.
    launch codex    One-command UX — start a passthrough proxy and spawn
                    OpenAI Codex CLI against it in the same terminal.
    verify proxy    Run the proxy-only e2e checklist (no harness binary).
    verify claude   Run the full ``claude`` e2e checklist.
    verify codex    Run the full ``codex`` e2e checklist.

Examples::

    nemo-switchyard passthrough --port 4000 --api-key sk-...
    nemo-switchyard passthrough --inbound anthropic --base-url https://...
    nemo-switchyard random-routing \\
        --strong-model openai/openai/openai/gpt-5.2 \\
        --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \\
        --strong-probability 0.5 --port 4000
    nemo-switchyard random-routing \\
        --preset opus_nemotron_super --strong-probability 0.5 --port 4000
    nemo-switchyard launch claude --model nvidia/moonshotai/kimi-k2.5
    nemo-switchyard launch claude --preset opus_kimi --strong-probability 0.5
    nemo-switchyard launch codex --model nvidia/moonshotai/kimi-k2.5
    nemo-switchyard verify proxy --model openai/openai/gpt-5.2
    nemo-switchyard verify claude --model nvidia/moonshotai/kimi-k2.5
    nemo-switchyard verify codex  --model nvidia/moonshotai/kimi-k2.5

V2 is intentionally lean — each subcommand delegates to
:class:`SwitchyardV2Recipes`, which owns chain assembly.  Shared CLI
plumbing (arg parsing, secrets loading, credential resolution, final
server wire-up) lives in :mod:`nemo_switchyard.foundation.server.server_util`
and is reused unchanged from the V1 entry point.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass

from nemo_switchyard.foundation.cli.config.user_config import (
    DEFAULT_INFERENCE_HUB_BASE_URL,
    DEFAULT_PROVIDER,
    LaunchConfig,
    ProviderConfig,
    UserConfig,
    UserCredentials,
    build_redacted_snapshot,
    get_config_path,
    get_credentials_path,
    load_user_config,
    load_user_credentials,
    reset_user_config,
    resolve_provider_connectivity,
    save_user_config,
    save_user_credentials,
)
from nemo_switchyard.foundation.cli.model_catalog.model_discovery import (
    ModelDiscoveryError,
    choose_default_claude_model,
    choose_default_codex_model,
    claude_model_candidates,
    codex_model_candidates,
    fetch_model_ids,
)
from nemo_switchyard.foundation.cli.tui.launch_config_wizard import LaunchConfigWizard
from nemo_switchyard.foundation.cli.tui.tui_session import TuiSession
from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.infra.recipes import SwitchyardV2Recipes
from nemo_switchyard.foundation.server.server_util import (
    DEFAULT_SECRETS_FILE,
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


def _quiet_dependency_loggers() -> None:
    """Keep third-party INFO logs from interrupting interactive CLI prompts."""

    for noisy in ("httpx", "httpcore", "openai", "anthropic", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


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


def _strip_forwarded_args(args: list[str] | None) -> list[str]:
    """Strip argparse's leading ``--`` sentinel from passthrough args."""

    forwarded = args or []
    if forwarded and forwarded[0] == "--":
        return forwarded[1:]
    return forwarded


def _resolve_launch_connectivity(
    args: argparse.Namespace,
    *,
    api_key_env_vars: tuple[str, ...],
) -> tuple[str | None, str]:
    """Resolve launch credentials without inheriting repo secrets port."""

    connectivity = resolve_provider_connectivity(
        cli_api_key=args.api_key,
        cli_base_url=args.base_url,
        api_key_env_vars=api_key_env_vars,
        base_url_env_vars=("NVIDIA_BASE_URL", "OPENAI_BASE_URL"),
        secrets=load_secrets(),
        secrets_section_priority=(DEFAULT_PROVIDER,),
    )
    return connectivity.api_key, connectivity.base_url


def _launch_requirements_satisfied(
    args: argparse.Namespace,
    *,
    target: str,
    api_key_env_vars: tuple[str, ...],
) -> bool:
    api_key, _base_url = _resolve_launch_connectivity(
        args, api_key_env_vars=api_key_env_vars,
    )
    if not api_key:
        return False
    if target == "claude":
        configured_launch = load_user_config().launch_target("claude")
        return bool(args.model or args.preset or configured_launch.model)
    configured_launch = load_user_config().launch_target("codex")
    return bool(args.model or configured_launch.model)


def _maybe_bootstrap_launch_config(
    args: argparse.Namespace,
    *,
    target: str,
    api_key_env_vars: tuple[str, ...],
) -> None:
    """Run first-time interactive config when launch needs persisted defaults."""

    if _launch_requirements_satisfied(
        args, target=target, api_key_env_vars=api_key_env_vars,
    ):
        return
    if not _is_interactive_terminal():
        one_off = "--model/--preset and --api-key" if target == "claude" else "--model and --api-key"
        raise SystemExit(
            f"Switchyard is missing {target} launch defaults. Run "
            f"`nemo-switchyard configure --target {target}` or pass "
            f"{one_off} for a one-off launch."
        )

    print(f"Switchyard is missing {target} launch defaults. Starting setup.")
    configure_args = argparse.Namespace(
        show=False,
        reset=False,
        target="provider" if target == "claude" and args.preset else target,
        provider=DEFAULT_PROVIDER,
        base_url=args.base_url,
        api_key=args.api_key,
        reuse_existing_provider=True,
        claude_model=args.model if target == "claude" and not args.preset else None,
        codex_model=args.model if target == "codex" else None,
        claude_reasoning_effort=getattr(args, "reasoning_effort", None),
        no_model_discovery=getattr(args, "no_model_discovery", False),
        no_tui=getattr(args, "no_tui", False),
    )
    _cmd_configure(configure_args)


def _is_interactive_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _build_launch_config_wizard(args: argparse.Namespace) -> LaunchConfigWizard:
    return LaunchConfigWizard(
        session=TuiSession.from_current_terminal(
            force_plain=bool(getattr(args, "no_tui", False)),
            input_fn=input,
            secret_fn=getpass.getpass,
            output_fn=print,
        ),
    )


def _discover_models(base_url: str, api_key: str, *, disabled: bool) -> list[str]:
    if disabled:
        return []
    try:
        return fetch_model_ids(base_url=base_url, api_key=api_key)
    except ModelDiscoveryError as exc:
        logger.warning("Could not fetch model catalog from %s: %s", base_url, exc)
        return []


def _cmd_configure(args: argparse.Namespace) -> None:
    """Set, show, or reset user-level launcher defaults."""

    if args.show:
        print(json.dumps(build_redacted_snapshot(), indent=2, sort_keys=True))
        return

    if args.reset:
        removed = reset_user_config()
        if removed:
            print("Removed Switchyard user config:")
            for path in removed:
                print(f"  {path}")
        else:
            print("No Switchyard user config found.")
        return

    provider = args.provider
    target_scope = getattr(args, "target", "all")
    configure_claude = target_scope in ("all", "claude")
    configure_codex = target_scope in ("all", "codex")
    existing_config = load_user_config()
    existing_credentials = load_user_credentials()
    existing_provider = existing_config.provider(provider)
    existing_claude = existing_config.launch_target("claude")
    existing_codex = existing_config.launch_target("codex")
    reuse_existing_provider = bool(getattr(args, "reuse_existing_provider", False))
    interactive = _is_interactive_terminal()
    wizard = _build_launch_config_wizard(args) if interactive else None
    if wizard:
        wizard.start(target=target_scope)

    base_url_default = existing_provider.base_url or DEFAULT_INFERENCE_HUB_BASE_URL
    if args.base_url:
        base_url = args.base_url
    elif reuse_existing_provider and existing_provider.base_url:
        base_url = existing_provider.base_url
    elif interactive and wizard:
        base_url = wizard.prompt_base_url(base_url_default)
    else:
        base_url = base_url_default

    api_key = args.api_key
    if not api_key:
        existing_api_key = existing_credentials.api_key(provider)
        if reuse_existing_provider and existing_api_key:
            api_key = existing_api_key
        elif interactive and wizard:
            api_key = wizard.prompt_api_key(existing_api_key)
        else:
            api_key = existing_api_key
    if not api_key:
        raise SystemExit(
            "configure requires an API key. Pass --api-key or run in an "
            "interactive terminal."
        )

    model_ids = (
        _discover_models(base_url, api_key, disabled=args.no_model_discovery)
        if configure_claude or configure_codex else []
    )
    discovered_claude = choose_default_claude_model(model_ids)
    discovered_codex = choose_default_codex_model(model_ids)

    claude_model = existing_claude.model
    claude_reasoning_effort = (
        existing_claude.reasoning_effort or ReasoningEffort.HIGH.value
    )
    if configure_claude:
        claude_default = args.claude_model or existing_claude.model or discovered_claude
        if not claude_default and not interactive:
            raise SystemExit(
                "No Claude model configured or discovered. Pass --claude-model "
                "or run interactively."
            )

        if args.claude_model:
            claude_model = args.claude_model
        elif interactive and wizard:
            claude_model = wizard.select_model(
                "Claude Code",
                preferred_model_ids=claude_model_candidates(model_ids),
                all_model_ids=model_ids,
                default=claude_default,
            )
        else:
            claude_model = claude_default

        reasoning_default = (
            args.claude_reasoning_effort
            or existing_claude.reasoning_effort
            or ReasoningEffort.HIGH.value
        )
        if args.claude_reasoning_effort:
            claude_reasoning_effort = args.claude_reasoning_effort
        elif interactive and wizard:
            claude_reasoning_effort = wizard.select_reasoning_effort(
                default=reasoning_default,
                choices=_REASONING_EFFORT_CHOICES,
            )
        else:
            claude_reasoning_effort = reasoning_default

    codex_model = existing_codex.model
    if configure_codex:
        codex_default = args.codex_model or existing_codex.model or discovered_codex
        if not codex_default and not interactive:
            raise SystemExit(
                "No Codex model configured or discovered. Pass --codex-model "
                "or run interactively."
            )

        if args.codex_model:
            codex_model = args.codex_model
        elif interactive and wizard:
            codex_model = wizard.select_model(
                "Codex",
                preferred_model_ids=codex_model_candidates(model_ids),
                all_model_ids=model_ids,
                default=codex_default,
            )
        else:
            codex_model = codex_default

    providers = dict(existing_config.providers or {})
    providers[provider] = ProviderConfig(base_url=base_url)
    launch = dict(existing_config.launch or {})
    if configure_claude:
        launch["claude"] = LaunchConfig(
            model=claude_model,
            reasoning_effort=claude_reasoning_effort,
        )
    if configure_codex:
        launch["codex"] = LaunchConfig(model=codex_model)
    save_user_config(
        UserConfig(
            default_provider=provider,
            providers=providers,
            launch=launch,
        ),
    )

    api_keys = dict(existing_credentials.api_keys or {})
    api_keys[provider] = api_key
    save_user_credentials(UserCredentials(api_keys=api_keys))

    print(f"Saved Switchyard config to {get_config_path()}")
    print(f"Saved Switchyard credentials to {get_credentials_path()}")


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

    V2 counterpart to V1's ``nemo-switchyard-v1 routellm --router-type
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


_DEFAULT_INFERENCE_HUB_BASE_URL = DEFAULT_INFERENCE_HUB_BASE_URL


def _cmd_launch_claude(args: argparse.Namespace) -> None:
    """One-command UX: start a V2 proxy and spawn ``claude`` against it.

    Two modes selected by mutually-exclusive flags or configured defaults:

    * ``--model`` or configured Claude model -> single-model passthrough. Each
      ``/v1/messages`` request has its model rewritten to ``--model``
      and forwarded to ``--base-url`` through the probe-selected
      native / translated chain.
    * ``--preset`` -> random routing via a named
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
    from nemo_switchyard.foundation.launchers.claude_code_launcher import (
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
    _maybe_bootstrap_launch_config(
        args,
        target="claude",
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"),
    )
    configured_launch = load_user_config().launch_target("claude")
    model = args.model or (None if args.preset else configured_launch.model)
    if not model and not args.preset:
        raise SystemExit(
            "launch claude: requires --model <name>, --preset <id>, or a "
            "configured Claude model. Run `nemo-switchyard configure` "
            f"or choose a preset: {', '.join(RandomRoutingPresets.RECIPES)}."
        )

    api_key, base_url = _resolve_launch_connectivity(
        args,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"),
    )

    if not api_key:
        logger.warning(
            "No API key resolved. Set --api-key, NVIDIA_API_KEY, OPENAI_API_KEY, "
            "run `nemo-switchyard configure`, or add secrets/secrets.json. "
            "Using 'dummy' as placeholder.",
        )
        api_key = "dummy"

    claude_args = _strip_forwarded_args(args.claude_args)
    reasoning_effort_raw = (
        args.reasoning_effort or configured_launch.reasoning_effort
    )
    try:
        reasoning_effort = (
            _parse_reasoning_effort(reasoning_effort_raw)
            if reasoning_effort_raw else None
        )
    except ValueError as exc:
        raise SystemExit(
            "launch claude: reasoning effort must be one of "
            f"{', '.join(_REASONING_EFFORT_CHOICES)}."
        ) from exc

    # -------------------- Passthrough path ----------------------------
    if model:
        raise SystemExit(launch_claude(
            model=model,
            base_url=base_url,
            api_key=api_key,
            port=args.port,
            timeout=args.timeout,
            reasoning_effort=reasoning_effort,
            claude_args=claude_args,
        ))

    # -------------------- Random-routing path -------------------------
    # Presets tolerate missing API keys so downstream backend
    # construction can surface credential misses. Base URL resolution
    # always yields an explicit value because launch has a built-in
    # Inference Hub default.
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
    has its model rewritten to ``--model`` (or the configured Codex model)
    and forwarded to
    ``--base-url`` through the OpenAI translation chain.  Codex doesn't
    have a Claude-Code-style "official Anthropic backend" to fall through
    to, so the launch_claude probe / native-passthrough path doesn't
    apply here; the chain is always the OpenAI-translation chain.

    Random-routing presets aren't exposed on this subcommand today.
    Callers who need the random-routing surface should use the standalone
    ``random-routing`` subcommand and launch ``codex`` themselves with
    its provider config pointed at the long-running server.
    """
    from nemo_switchyard.foundation.launchers.codex_cli_launcher import launch_codex

    _maybe_bootstrap_launch_config(
        args,
        target="codex",
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
    )
    configured_launch = load_user_config().launch_target("codex")
    model = args.model or configured_launch.model
    if not model:
        raise SystemExit(
            "launch codex: requires --model <name> or a configured Codex "
            "model. Run `nemo-switchyard configure`."
        )

    api_key, base_url = _resolve_launch_connectivity(
        args,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
    )

    if not api_key:
        logger.warning(
            "No API key resolved. Set --api-key, NVIDIA_API_KEY, OPENAI_API_KEY, "
            "run `nemo-switchyard configure`, or add secrets/secrets.json. "
            "Using 'dummy' as placeholder.",
        )
        api_key = "dummy"

    codex_args = _strip_forwarded_args(args.codex_args)

    raise SystemExit(launch_codex(
        model=model,
        base_url=base_url,
        api_key=api_key,
        port=args.port,
        timeout=args.timeout,
        codex_args=codex_args,
    ))


# ---------------------------------------------------------------------------
# Subcommand: verify {proxy,claude,codex}
# ---------------------------------------------------------------------------


# Default verify model.  Matches ``tests/offline_production_tests/conftest.py``
# (NVIDIA inference-api) so a user with secrets/secrets.json wired up can
# run ``nemo-switchyard verify proxy`` with no args at all and get a
# meaningful pass/fail.
_DEFAULT_VERIFY_MODEL = "openai/openai/gpt-5.2"

# Env vars and secrets-section priority verified by ``verify``.  Same
# resolution order as :func:`_resolve_verify_credentials` uses through
# ``resolve_config_with_secrets`` — kept as module constants so the
# diagnostic helper can iterate them in the same order without importing
# private helper internals.
_VERIFY_API_KEY_ENV_VARS: tuple[str, ...] = (
    "NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
)
_VERIFY_SECRETS_PRIORITY: tuple[str, ...] = ("nvidia",)


@dataclass
class _CredentialAttempt:
    """One row of the credential-resolution diagnostic.

    ``label`` is a stable short token (``"--api-key"`` /
    ``"$NVIDIA_API_KEY"`` / ``"secrets.json[nvidia]"``) suitable for
    both the user-facing error table and the ``key_source`` label
    forwarded into :func:`verify_proxy` (which surfaces it in
    step 1's success line and step 2's 401 hint).

    ``status`` is the human-readable verdict for that source:
    ``"not provided"``, ``"set (32 chars)"``, ``"file not found"``,
    ``"missing 'api_key' field"``, etc.

    ``has_value`` is True iff the source produced a non-empty key.
    The first :class:`_CredentialAttempt` with ``has_value=True`` is
    the resolved key — same waterfall as
    :func:`resolve_config_with_secrets`.
    """

    label: str
    status: str
    has_value: bool


def _redact_status(value: str | None) -> str:
    """Render an env-var / secrets-field value as a status string.

    ``None`` ⇒ ``"not set"``.  Empty string ⇒ ``"empty (0 chars)"`` so
    the user notices an env var that was set but exported as empty
    (a common subtle bug).  Otherwise ``"set (N chars)"`` — the char
    count helps the user spot truncation without exposing the secret.
    """
    if value is None:
        return "not set"
    if not value:
        return "empty (0 chars)"
    return f"set ({len(value)} chars)"


def _diagnose_credential_resolution(
    args: argparse.Namespace,
) -> tuple[str | None, str | None, str | None, list[_CredentialAttempt]]:
    """Walk the same waterfall as ``_resolve_verify_credentials`` but
    record every source we touched along the way.

    Returns ``(api_key, base_url, key_source, attempts)``:

    * ``api_key`` / ``base_url`` — same values
      :func:`resolve_config_with_secrets` would return.
    * ``key_source`` — the ``label`` of the first attempt whose
      ``has_value`` is True, or ``None`` when nothing produced a key.
    * ``attempts`` — every source we considered, in resolution order.
      Always non-empty.  Used to build the tabulated error message
      when no source produced a key.

    The walk *parallels* :func:`resolve_config_with_secrets` rather
    than wrapping it because the underlying helper only returns the
    final ``(key, url)`` tuple — it has no notion of "which source
    won".  Duplication here is bounded (one waterfall, six sources)
    and the diagnostic UX is the whole point of the wrapper.
    """
    attempts: list[_CredentialAttempt] = []
    resolved_key: str | None = None
    key_source: str | None = None

    def _record(label: str, value: str | None, status: str) -> None:
        """Append a row to ``attempts`` and pin the resolved key on
        the first non-empty value.  ``status`` is overridable so
        secrets-file rows can carry per-section context (file
        missing vs. field missing vs. set).
        """
        nonlocal resolved_key, key_source
        has_value = bool(value)
        attempts.append(_CredentialAttempt(label, status, has_value))
        if has_value and resolved_key is None:
            resolved_key = value
            key_source = label

    # 1. --api-key
    cli_key = args.api_key
    _record(
        "--api-key",
        cli_key,
        "provided" if cli_key else "not provided",
    )

    # 2. env vars (in order)
    for env_var in _VERIFY_API_KEY_ENV_VARS:
        env_value = os.environ.get(env_var)
        _record(f"${env_var}", env_value, _redact_status(env_value))

    # 3. secrets.json — break down failure modes so the user knows
    # whether the file is missing, the section is missing, or the
    # field is missing.  Each is a different fix.
    secrets_path = DEFAULT_SECRETS_FILE
    if not secrets_path.exists():
        for section_name in _VERIFY_SECRETS_PRIORITY:
            _record(
                f"secrets.json[{section_name}.api_key]",
                None,
                f"file not found ({secrets_path})",
            )
    else:
        secrets = load_secrets()
        for section_name in _VERIFY_SECRETS_PRIORITY:
            section_body = secrets.get(section_name)
            label = f"secrets.json[{section_name}.api_key]"
            # ``SecretsFile`` types every section as a Mapping, so the
            # only structural failures we surface are "section missing"
            # and "section present but no api_key field".  A malformed
            # JSON file would have crashed in :func:`load_secrets`
            # already, so we don't double-check the section's type here.
            if section_body is None:
                _record(label, None, f"section '{section_name}' missing")
                continue
            value = section_body.get("api_key")
            if not isinstance(value, str):
                _record(label, None, "field missing")
                continue
            _record(label, value, _redact_status(value))

    # base_url has its own waterfall (CLI / env / secrets) but verify's
    # error story doesn't need a per-source breakdown — the launchers
    # default to NVIDIA Inference Hub when nothing is supplied, and
    # that fallback is correct for ~all users.  So we just resolve via
    # the existing helper for the URL side; the diagnostic above
    # already gives us the key.
    args.api_base = args.base_url
    _, base_url = resolve_config_with_secrets(
        args,
        api_key_env_vars=_VERIFY_API_KEY_ENV_VARS,
        base_url_env_vars=("NVIDIA_BASE_URL", "OPENAI_BASE_URL"),
        secrets_section_priority=_VERIFY_SECRETS_PRIORITY,
    )

    return resolved_key, base_url, key_source, attempts


def _format_credential_failure(attempts: list[_CredentialAttempt]) -> str:
    """Render the multi-line tabulated diagnostic for the no-key case.

    Goal: the user sees, at a glance, *every* source verify checked
    and *what was wrong with each one*, plus a concrete "to fix:"
    pointer for the most common case.  Aligning the labels makes the
    table scannable in dark-mode terminals where the eye is doing
    column scanning, not word reading.
    """
    width = max(len(a.label) for a in attempts) + 2
    lines = [
        "verify: no API key resolved.  Tried:",
    ]
    for attempt in attempts:
        lines.append(f"  {attempt.label.ljust(width)}{attempt.status}")
    lines.append("")
    lines.append(
        "To fix, set ONE of the above sources.  Most common:",
    )
    lines.append(
        "  export NVIDIA_API_KEY=sk-...   "
        "# (or any other env var listed above)",
    )
    lines.append(
        "  cp secrets/secrets.template.json secrets/secrets.json   "
        "# then edit it",
    )
    return "\n".join(lines)


def _resolve_verify_credentials(
    args: argparse.Namespace,
) -> tuple[str, str, str | None]:
    """Common credential resolution for all three ``verify`` modes.

    Mirrors :func:`_cmd_launch_claude` / :func:`_cmd_launch_codex`:
    ``--api-key`` / ``NVIDIA_API_KEY`` / ``OPENAI_API_KEY`` /
    ``ANTHROPIC_API_KEY`` / secrets.json waterfall; ``--base-url`` /
    ``NVIDIA_BASE_URL`` / ``OPENAI_BASE_URL`` waterfall; defaults to
    NVIDIA Inference Hub when the user didn't supply one.

    Unlike the launchers, this helper raises ``SystemExit`` with a
    *tabulated* error rather than warning + injecting a ``"dummy"``
    placeholder.  Verify is *the* command that confirms credential
    resolution works — silently masking a missing key would defeat
    the whole purpose, and a generic "set one of these" hint makes
    the user check every source instead of pointing them at the one
    they actually broke.

    Returns ``(api_key, base_url, key_source)`` where ``key_source``
    is the human label of the source that produced the key (e.g.
    ``"$NVIDIA_API_KEY"``).  Forwarded to the verify orchestrators
    so the credential-step's success line and the backend-reach
    step's 401 hint can name the source by hand.
    """
    api_key, base_url, key_source, attempts = (
        _diagnose_credential_resolution(args)
    )
    resolved_base_url = base_url or _DEFAULT_INFERENCE_HUB_BASE_URL
    if not api_key:
        raise SystemExit(_format_credential_failure(attempts))
    return api_key, resolved_base_url, key_source


def _cmd_verify_proxy(args: argparse.Namespace) -> None:
    """Run the proxy-only verify checklist."""
    from nemo_switchyard.foundation.server.verify import verify_proxy

    api_key, base_url, key_source = _resolve_verify_credentials(args)
    raise SystemExit(verify_proxy(
        model=args.model,
        base_url=base_url,
        api_key=api_key,
        port=args.port,
        timeout=args.timeout,
        key_source=key_source,
    ))


def _cmd_verify_claude(args: argparse.Namespace) -> None:
    """Run the full ``claude`` e2e verify checklist."""
    from nemo_switchyard.foundation.server.verify import verify_claude

    api_key, base_url, key_source = _resolve_verify_credentials(args)
    raise SystemExit(verify_claude(
        model=args.model,
        base_url=base_url,
        api_key=api_key,
        port=args.port,
        timeout=args.timeout,
        key_source=key_source,
    ))


def _cmd_verify_codex(args: argparse.Namespace) -> None:
    """Run the full ``codex`` e2e verify checklist."""
    from nemo_switchyard.foundation.server.verify import verify_codex

    api_key, base_url, key_source = _resolve_verify_credentials(args)
    raise SystemExit(verify_codex(
        model=args.model,
        base_url=base_url,
        api_key=api_key,
        port=args.port,
        timeout=args.timeout,
        key_source=key_source,
    ))


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nemo-switchyard",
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
            "replacement for ``nemo-switchyard-v1 routellm --router-type "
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
            "tasks. Set to 'none' when the model rejects Switchyard's "
            "reasoning tuning and should receive the client's body "
            "unchanged. Set to 'disabled' when the weak tier is a "
            "cost-minimized non-reasoning model and you want to strip "
            "any ``reasoning_effort`` the client sent "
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

    # -- configure --
    cfg = subparsers.add_parser(
        "configure",
        help="Store default provider credentials and launch models",
        description=(
            "Persist user-level Switchyard defaults under "
            "~/.config/nemo-switchyard. Credentials are stored separately "
            "from non-secret config with owner-only file permissions."
        ),
    )
    cfg_mode = cfg.add_mutually_exclusive_group()
    cfg_mode.add_argument(
        "--show", action="store_true",
        help="Print current user config with API keys redacted",
    )
    cfg_mode.add_argument(
        "--reset", action="store_true",
        help="Delete persisted user config and credentials",
    )
    cfg.add_argument(
        "--target", type=str, default="all",
        choices=("all", "provider", "claude", "codex"),
        help=(
            "Which defaults to configure: provider credentials only, "
            "Claude Code, Codex, or all (default: all)"
        ),
    )
    cfg.add_argument(
        "--provider", type=str, default=DEFAULT_PROVIDER,
        help="Provider id to configure (default: nvidia)",
    )
    cfg.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Backend base URL to save (default: "
            f"{_DEFAULT_INFERENCE_HUB_BASE_URL})"
        ),
    )
    cfg.add_argument(
        "--api-key", type=str, default=None,
        help="API key to save. Omit in an interactive terminal to be prompted.",
    )
    cfg.add_argument(
        "--claude-model", type=str, default=None,
        help="Claude Code default model. Omit to select from GET /models.",
    )
    cfg.add_argument(
        "--codex-model", type=str, default=None,
        help="Codex default model. Omit to select from GET /models.",
    )
    cfg.add_argument(
        "--claude-reasoning-effort", type=str, default=None,
        choices=_REASONING_EFFORT_CHOICES,
        help="Claude Code reasoning effort to save (default: high)",
    )
    cfg.add_argument(
        "--no-model-discovery", action="store_true",
        help="Skip GET /models and rely on explicit or existing model values",
    )
    cfg.add_argument(
        "--no-tui", action="store_true",
        help="Use plain text prompts instead of the interactive terminal selector",
    )
    cfg.set_defaults(func=_cmd_configure)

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
            "Two modes:\n"
            "  --model X   single-model passthrough — every request is "
            "rewritten to model=X and forwarded to --base-url. If omitted, "
            "the configured Claude model is used.\n"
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
            "with --preset; falls back to `configure` defaults."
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
        help=(
            "API key (falls back to NVIDIA_API_KEY, OPENAI_API_KEY, "
            "user config, secrets.json)"
        ),
    )
    lc.add_argument(
        "--reasoning-effort", type=str, default=None,
        choices=_REASONING_EFFORT_CHOICES,
        help=(
            "Passthrough mode: reasoning effort to apply. Falls back to "
            "the configured Claude setting."
        ),
    )
    lc.add_argument(
        "--no-model-discovery", action="store_true",
        help="First-run setup: skip GET /models and type the model manually",
    )
    lc.add_argument(
        "--no-tui", action="store_true",
        help="First-run setup: use plain text prompts instead of the TUI selector",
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
            "to model=X and forwarded to --base-url. If omitted, the "
            "configured Codex model is used. Random-routing isn't "
            "wired in here yet — use the standalone `random-routing` "
            "subcommand if you need it."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cx.add_argument(
        "--model", type=str, default=None,
        help=(
            "Model name on the backend (e.g. nvidia/moonshotai/kimi-k2.5). "
            "Falls back to `configure` defaults."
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
        help=(
            "API key (falls back to NVIDIA_API_KEY, OPENAI_API_KEY, "
            "user config, secrets.json)"
        ),
    )
    cx.add_argument(
        "--no-model-discovery", action="store_true",
        help="First-run setup: skip GET /models and type the model manually",
    )
    cx.add_argument(
        "--no-tui", action="store_true",
        help="First-run setup: use plain text prompts instead of the TUI selector",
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

    # -- verify --
    verify = subparsers.add_parser(
        "verify",
        help="Run the e2e installation checklist (smoke test for users)",
        description=(
            "Sequenced pass/fail checklist that confirms a user's "
            "switchyard install works end-to-end.  Three modes:\n\n"
            "  proxy   — backend + chain only, no harness binary required.\n"
            "  claude  — full e2e: proxy + spawn `claude -p \"...\"`.\n"
            "  codex   — full e2e: proxy + spawn `codex exec \"...\"`.\n\n"
            "Doubles as the offline e2e production gate: each mode is "
            "covered by an opt-in pytest test in "
            "tests/offline_production_tests/v2/test_verify_e2e.py that "
            "shells out to this same CLI and asserts exit 0."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    verify_sub = verify.add_subparsers(dest="verify_target", help="Mode to verify")

    # Common verify-mode args — same shape across all three sub-modes.
    # Factored into a helper rather than a parent argparse parser
    # because each sub-mode wants its own help blurb on these flags
    # without parent-parser inheritance making the help messy.
    def _add_verify_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--model", type=str, default=_DEFAULT_VERIFY_MODEL,
            help=(
                "Model to verify against the backend (default: "
                f"{_DEFAULT_VERIFY_MODEL}, matches the e2e test default)."
            ),
        )
        p.add_argument(
            "--base-url", type=str, default=None,
            help=(
                "Backend base URL (default: "
                f"{_DEFAULT_INFERENCE_HUB_BASE_URL}, or NVIDIA_BASE_URL "
                "/ OPENAI_BASE_URL env var)."
            ),
        )
        p.add_argument(
            "--api-key", type=str, default=None,
            help=(
                "API key (falls back to NVIDIA_API_KEY, OPENAI_API_KEY, "
                "secrets.json).  No 'dummy' placeholder fallback — verify "
                "fails fast on a missing key by design."
            ),
        )
        p.add_argument(
            "--port", type=int, default=None,
            help="Proxy port (default: auto-pick free port)",
        )
        p.add_argument(
            "--timeout", type=float, default=None,
            help="Request timeout in seconds for the backend LLM client",
        )

    # -- verify proxy --
    vp = verify_sub.add_parser(
        "proxy",
        help="Verify proxy + backend only (no harness binary required)",
        description=(
            "Run the proxy-only checklist:\n"
            "  1. Resolve credentials\n"
            "  2. Reach backend (GET /models)\n"
            "  3. Probe /v1/messages support (informational)\n"
            "  4. Start V2 proxy on a free port\n"
            "  5. Round-trip a chat completion through the chain\n"
            "  6. Tear down proxy\n\n"
            "Fast (~1-3s on a healthy stack), no extra dependencies. "
            "Suitable for K8s readiness probes and pre-deployment "
            "smoke tests."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_verify_args(vp)
    vp.set_defaults(func=_cmd_verify_proxy)

    # -- verify claude --
    vc = verify_sub.add_parser(
        "claude",
        help="Verify the full launch-claude path end-to-end",
        description=(
            "Run the proxy-only checklist plus:\n"
            "  + Locate the `claude` binary on PATH or fallback paths\n"
            "  + Spawn `claude -p \"<smoke prompt>\" --max-turns 1` "
            "against the proxy with the same env-var contract "
            "launch_claude uses\n"
            "  + Validate exit 0 + non-empty stdout\n\n"
            "Requires `claude` to be installed (curl -fsSL "
            "https://claude.ai/install.sh | bash)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_verify_args(vc)
    vc.set_defaults(func=_cmd_verify_claude)

    # -- verify codex --
    vx = verify_sub.add_parser(
        "codex",
        help="Verify the full launch-codex path end-to-end",
        description=(
            "Run the proxy-only checklist plus:\n"
            "  + Locate the `codex` binary on PATH or fallback paths\n"
            "  + Spawn `codex exec \"<smoke prompt>\"` against the "
            "proxy with the same six -c provider overrides launch_codex "
            "uses\n"
            "  + Validate exit 0 + non-empty stdout\n\n"
            "Requires `codex` to be installed "
            "(npm install -g @openai/codex).  Skips the Anthropic "
            "/v1/messages probe step — codex always uses the OpenAI "
            "translation chain."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_verify_args(vx)
    vx.set_defaults(func=_cmd_verify_codex)

    def _verify_help(args: argparse.Namespace) -> None:  # noqa: ARG001
        verify.print_help()
        raise SystemExit(1)
    verify.set_defaults(func=_verify_help)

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
    _quiet_dependency_loggers()

    parser = _build_parser()
    args = parser.parse_args()

    if not hasattr(args, "func"):
        parser.print_help()
        raise SystemExit(1)

    args.func(args)


if __name__ == "__main__":
    main()
