#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified CLI entry point for the ``Switchyard`` server.

Exposed as the ``switchyard`` console script.

Subcommands:
    passthrough      Direct proxy to a single OpenAI-compatible backend.
    random-routing   Weighted-coin strong/weak routing for benchmarks
                     (TerminalBench, PinchBench, SWE-bench).
    latency-service  Health-aware multi-endpoint routing via the central
                     Latency Service; tier filter then inverse-latency
                     weighted selection within the winning tier.
    launch claude    One-command UX — start a passthrough or random-routing
                     proxy and spawn Claude Code against it in the same
                     terminal.
    launch codex    One-command UX — start a proxy and spawn OpenAI Codex
                    CLI against it in the same terminal.
    verify proxy    Run the proxy-only e2e checklist (no harness binary).
    verify claude   Run the full ``claude`` e2e checklist.
    verify codex    Run the full ``codex`` e2e checklist.
    status          Show saved defaults, binary paths, and optional backend check.
    models          List/search backend models.

Examples::

    switchyard passthrough --port 4000 --api-key sk-...
    switchyard passthrough --inbound anthropic --base-url https://...
    switchyard random-routing \\
        --strong-model openai/openai/openai/gpt-5.2 \\
        --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \\
        --strong-probability 0.5 --port 4000
    switchyard random-routing \\
        --preset opus_nemotron_super --strong-probability 0.5 --port 4000
    switchyard latency-service \\
        --latency-url https://ih-latency-api-dev.nvidia.com \\
        --endpoint openai/openai/gpt-5.5 \\
        --endpoint azure/openai/gpt-5.5 \\
        --base-url https://inference-api.nvidia.com/v1 \\
        --port 4000
    switchyard launch claude --model nvidia/moonshotai/kimi-k2.5
    switchyard launch claude --preset opus_kimi --strong-probability 0.5
    switchyard launch codex --model nvidia/moonshotai/kimi-k2.5
    switchyard verify proxy --model openai/openai/gpt-5.2
    switchyard verify claude --model nvidia/moonshotai/kimi-k2.5
    switchyard verify codex  --model nvidia/moonshotai/kimi-k2.5

Intentionally lean — each subcommand delegates to
:class:`SwitchyardRecipes`, which owns chain assembly.  Shared CLI
plumbing (arg parsing, secrets loading, credential resolution, final
server wire-up) lives in :mod:`switchyard.server.server_util`

"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass

from switchyard.cli.command_utils import (
    REASONING_EFFORT_CHOICES as _REASONING_EFFORT_CHOICES,
)
from switchyard.cli.command_utils import (
    ROUTING_MODE_CHOICES as _ROUTING_MODE_CHOICES,
)
from switchyard.cli.command_utils import (
    parse_probability,
    strip_forwarded_args,
)
from switchyard.cli.command_utils import (
    parse_reasoning_effort as _parse_reasoning_effort,
)
from switchyard.cli.command_utils import (
    quiet_dependency_loggers as _quiet_dependency_loggers,
)
from switchyard.cli.config.user_config import (
    DEFAULT_INFERENCE_HUB_BASE_URL,
    DEFAULT_PROVIDER,
    resolve_provider_connectivity,
)
from switchyard.cli.configure_command import (
    cmd_configure,
)
from switchyard.cli.intake_cli_config import IntakeCliConfig
from switchyard.cli.launch_command import (
    cmd_launch_claude,
    cmd_launch_codex,
)
from switchyard.cli.model_catalog.model_discovery import fetch_model_ids
from switchyard.cli.models import ModelListRequest, render_models
from switchyard.cli.status import StatusRequest, render_status
from switchyard.lib.backends.llm_backend_tuning import (
    LLMBackendTuning,
)
from switchyard.lib.factories.intake_sink import (
    IntakeSinkConfig,
    IntakeSinkFactory,
)
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    BackendTier,
    RandomRoutingConfig,
    RandomRoutingPresets,
)
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.server.server_util import (
    DEFAULT_SECRETS_FILE,
    add_common_args,
    add_transport_args,
    build_and_serve,
    load_secrets,
    resolve_config_with_secrets,
    resolve_credentials_from_env,
    resolve_port,
)

logger = logging.getLogger(__name__)

# Historical private aliases kept for tests and local call sites while the
# implementation lives in smaller command modules.
_parse_probability = parse_probability
_strip_forwarded_args = strip_forwarded_args

_DEFAULT_INFERENCE_HUB_BASE_URL = DEFAULT_INFERENCE_HUB_BASE_URL


def _resolve_intake_config(args: argparse.Namespace) -> IntakeSinkConfig | None:
    intake = IntakeCliConfig.from_server_args(args)
    if not intake.enabled:
        return None
    return IntakeSinkConfig(
        intake_base_url=intake.base_url,
        workspace=intake.workspace,
        api_key=intake.api_key,
    )


def _resolve_intake_processors(
    args: argparse.Namespace,
) -> tuple[list[RequestProcessor], list[ResponseProcessor]]:
    intake = _resolve_intake_config(args)
    if intake is None:
        return [], []
    factory = IntakeSinkFactory()
    try:
        request_pipeline = factory.build_request_pipeline(intake)
        response_pipeline = factory.build_response_pipeline(intake)
    except RuntimeError as exc:
        raise SystemExit(f"--intake-enabled: {exc}") from exc
    return list(request_pipeline.processors), list(response_pipeline.processors)


def _add_intake_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--intake-enabled",
        action="store_true",
        help=(
            "Enable the Intake sink; requests still opt in with store=true "
            "or x-switchyard-intake-enabled=true"
        ),
    )
    parser.add_argument(
        "--intake-base-url",
        type=str,
        default=None,
        help="Intake base URL override (default: NMP SDK config)",
    )
    parser.add_argument(
        "--intake-workspace",
        type=str,
        default=None,
        help="Workspace name override (default: NMP SDK config)",
    )
    parser.add_argument(
        "--intake-api-key",
        type=str,
        default=None,
        help="Bearer token override (default: SDK auth or NMP_ACCESS_TOKEN)",
    )


def _add_launch_intake_args(parser: argparse.ArgumentParser) -> None:
    """
    Attach ``--enable-intake`` + companion args to a ``launch`` subparser.
    """
    parser.add_argument(
        "--enable-intake",
        action="store_true",
        help=(
            "Wire intake into both the in-process proxy and the spawned "
            "client. Uses the NMP SDK's configured credentials by default "
            "(run `nmp auth login --base-url https://nmp.dev.aire.nvidia.com` "
            "once). Override with --intake-base-url / --intake-api-key for "
            "headless or CI use."
        ),
    )
    parser.add_argument(
        "--intake-base-url", type=str, default=None,
        help=(
            "Override the intake base URL (default: read from nmp config "
            "or $SWITCHYARD_INTAKE_BASE_URL)."
        ),
    )
    parser.add_argument(
        "--intake-workspace", type=str, default=None,
        help=(
            "Override the workspace for intake entries (default: "
            "$SWITCHYARD_INTAKE_WORKSPACE, then the NMP SDK config)."
        ),
    )
    parser.add_argument(
        "--intake-api-key", type=str, default=None,
        help=(
            "Override the bearer token (default: read from nmp config — "
            "with refresh — or fall back to $SWITCHYARD_INTAKE_API_KEY / "
            "$NMP_ACCESS_TOKEN). Setting this opts out of the SDK's "
            "config-based bootstrap and disables transparent refresh."
        ),
    )
    parser.add_argument(
        "--intake-app", type=str, default=None,
        help=(
            "App name for entry context (default: $SWITCHYARD_INTAKE_APP, "
            "then a launcher-specific default)."
        ),
    )
    parser.add_argument(
        "--intake-task", type=str, default=None,
        help=(
            "Task name for entry context (default: $SWITCHYARD_INTAKE_TASK, "
            "then 'developer-session')."
        ),
    )
    parser.add_argument(
        "--intake-session-id", type=str, default=None,
        help=(
            "Session id stamped on every entry. Defaults to "
            "$SWITCHYARD_SESSION_ID, then '<target>-<unix-ms>-<rand>'."
        ),
    )


def _cmd_configure(args: argparse.Namespace) -> None:
    cmd_configure(args)


def _cmd_launch_claude(args: argparse.Namespace) -> None:
    cmd_launch_claude(args)


def _cmd_launch_codex(args: argparse.Namespace) -> None:
    cmd_launch_codex(args)


# ---------------------------------------------------------------------------
# Subcommand: passthrough
# ---------------------------------------------------------------------------


def _cmd_passthrough(args: argparse.Namespace) -> None:
    """Direct proxy to a single OpenAI-compatible backend via ``Switchyard``."""
    inbound = args.inbound or "openai"
    check_anthropic = inbound in ("anthropic", "both")
    api_key, base_url = resolve_credentials_from_env(
        args, check_anthropic=check_anthropic,
    )

    # Fall back to secrets.json for port + credentials.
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

    extra_request_processors, extra_response_processors = _resolve_intake_processors(
        args,
    )

    switchyard = SwitchyardRecipes.passthrough_recipe(
        api_key=api_key,
        base_url=base_url,
        timeout=args.timeout,
        extra_request_processors=extra_request_processors,
        extra_response_processors=extra_response_processors,
    )

    logger.info(
        "Switchyard passthrough: inbound=%s, base_url=%s",
        inbound, base_url or "<default>",
    )

    import uvicorn

    from switchyard.server.switchyard_app import build_switchyard_app

    app = build_switchyard_app(switchyard)
    port = args.port if isinstance(args.port, int) else resolve_port()
    uvicorn.run(app, host=args.host, port=port, reload=args.reload)


# ---------------------------------------------------------------------------
# Subcommand: latency-service
# ---------------------------------------------------------------------------


_LATENCY_ENDPOINT_OVERRIDE_KEYS = ("base_url", "api_key", "timeout")


def _parse_endpoint_spec(spec: str) -> dict[str, str]:
    """Parse a ``--endpoint MODEL[,key=value,...]`` argument into a dict.

    The leading comma-separated token is the model id; subsequent
    ``key=value`` tokens override the shared base_url / api_key / timeout
    on a per-endpoint basis.  Raises :class:`SystemExit` with a
    flag-quoted message on malformed input.
    """
    parts = spec.split(",")
    head = parts[0].strip()
    if not head:
        raise SystemExit(
            "--endpoint: model id is required "
            "(form: MODEL[,base_url=URL,api_key=KEY,timeout=N])"
        )
    parsed: dict[str, str] = {"model": head}
    for part in parts[1:]:
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(
                f"--endpoint: invalid override '{part}' "
                f"(expected key=value among "
                f"{', '.join(_LATENCY_ENDPOINT_OVERRIDE_KEYS)})"
            )
        key, value = part.split("=", 1)
        key, value = key.strip(), value.strip()
        if key not in _LATENCY_ENDPOINT_OVERRIDE_KEYS:
            raise SystemExit(
                f"--endpoint: unknown key '{key}' "
                f"(allowed: {', '.join(_LATENCY_ENDPOINT_OVERRIDE_KEYS)})"
            )
        parsed[key] = value
    return parsed


def _cmd_latency_service(args: argparse.Namespace) -> None:
    """Health-aware multi-endpoint routing via the Latency Service.

    Mirrors :func:`_cmd_passthrough` in shape: resolve CLI flags with
    env-var fallback, build a recipe, hand the resulting ``Switchyard``
    to ``build_switchyard_app``, and serve.

    Resolution precedence per knob:
        * ``--latency-url``    → ``LATENCY_SERVICE_URL``
        * ``--endpoint``       → ``LATENCY_ENDPOINTS`` (comma-separated
          model ids — uses shared ``--api-key`` / ``--base-url``)
        * ``--api-key``        → ``NVIDIA_API_KEY`` → ``OPENAI_API_KEY``
        * ``--base-url``       → ``NVIDIA_BASE_URL`` → ``OPENAI_BASE_URL``

    Missing required values raise :class:`SystemExit` with a message
    naming both the flag and the env var so the user can pick whichever
    surface fits their deployment.
    """
    from switchyard.lib.config import LatencyServiceEndpoint

    latency_url = args.latency_url or os.environ.get("LATENCY_SERVICE_URL")
    if not latency_url:
        raise SystemExit(
            "Latency Service URL is required: pass --latency-url "
            "or set LATENCY_SERVICE_URL"
        )

    shared_api_key = (
        args.api_key
        or os.environ.get("NVIDIA_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    shared_base_url = (
        args.base_url
        or os.environ.get("NVIDIA_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
    )

    raw_specs: list[str] = list(args.endpoint or [])
    if not raw_specs:
        env_specs = os.environ.get("LATENCY_ENDPOINTS", "").strip()
        if env_specs:
            raw_specs = [s.strip() for s in env_specs.split(",") if s.strip()]
    if not raw_specs:
        raise SystemExit(
            "At least one --endpoint is required "
            "(or set LATENCY_ENDPOINTS=model1,model2 for shared "
            "base_url / api_key)"
        )

    endpoints: list[LatencyServiceEndpoint] = []
    for spec in raw_specs:
        parsed = _parse_endpoint_spec(spec)
        endpoint_base_url = parsed.get("base_url") or shared_base_url
        endpoint_api_key = parsed.get("api_key") or shared_api_key
        timeout: float | None = None
        if "timeout" in parsed:
            try:
                timeout = float(parsed["timeout"])
            except ValueError as exc:
                raise SystemExit(
                    f"--endpoint {parsed['model']}: invalid timeout "
                    f"'{parsed['timeout']}' (expected float seconds)"
                ) from exc
        if not endpoint_base_url:
            raise SystemExit(
                f"--endpoint {parsed['model']}: base_url is required "
                "(set base_url=... on the endpoint, pass --base-url, "
                "or set NVIDIA_BASE_URL / OPENAI_BASE_URL)"
            )
        endpoints.append(
            LatencyServiceEndpoint(
                model=parsed["model"],
                base_url=endpoint_base_url,
                api_key=endpoint_api_key,
                timeout=timeout,
            )
        )

    switchyard = SwitchyardRecipes.latency_service_recipe(
        latency_service_url=latency_url,
        endpoints=endpoints,
        poll_interval_s=args.poll_interval_s,
        poll_timeout_s=args.poll_timeout_s,
        max_retries=args.max_retries,
    )

    logger.info(
        "Switchyard latency-service: url=%s endpoints=%s "
        "poll_interval=%.1fs max_retries=%d",
        latency_url,
        [e.model for e in endpoints],
        args.poll_interval_s,
        args.max_retries,
    )

    import uvicorn

    from switchyard.server.switchyard_app import build_switchyard_app

    app = build_switchyard_app(switchyard)
    port = args.port if isinstance(args.port, int) else resolve_port()
    uvicorn.run(app, host=args.host, port=port, reload=args.reload)


# ---------------------------------------------------------------------------
# Subcommand: noop
# ---------------------------------------------------------------------------


def _cmd_noop(args: argparse.Namespace) -> None:
    """No-Op backend — fixed response, no LLM call. For proxy benchmarking."""
    switchyard = SwitchyardRecipes.noop_recipe()
    logger.info("Switchyard noop: all requests answered with a fixed response")

    import uvicorn

    from switchyard.server.switchyard_app import build_switchyard_app

    app = build_switchyard_app(switchyard)
    port = args.port if isinstance(args.port, int) else resolve_port()
    uvicorn.run(app, host=args.host, port=port, reload=args.reload)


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
) -> BackendTier:
    """Assemble one :class:`BackendTier` from CLI flags.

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
        "Switchyard random-routing %s tier: model=%s format=%s base_url=%s "
        "max_output_tokens=%s reasoning_effort=%s",
        label, model, backend_format, effective_base or "<default>",
        max_output_tokens, reasoning_effort,
    )
    return BackendTier(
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
    updates: dict[str, object] = {"preset": args.preset}
    if args.disable_stats:
        updates["enable_stats"] = False
    config = config.model_copy(update=updates)
    logger.info(
        "Switchyard random-routing preset=%s strong=%s weak=%s",
        args.preset, config.strong.model, config.weak.model,
    )
    return config


def _cmd_random_routing(args: argparse.Namespace) -> None:
    """Weighted-coin routing between two tiers via ``Switchyard``.

    Counterpart to the legacy ``routellm --router-type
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
    # so mirror it onto ``api_base`` before resolving.  Keeps the legacy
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

    extra_request_processors, extra_response_processors = _resolve_intake_processors(
        args,
    )

    # ``args.preset`` is truthy only on the preset CLI path; raw-flag
    # invocations leave it ``None`` so ``_server_config.preset`` in
    # saved stats.json reflects that accurately.
    switchyard = SwitchyardRecipes.random_routing_recipe(
        config,
        preset=args.preset or None,
        extra_request_processors=extra_request_processors,
        extra_response_processors=extra_response_processors,
    )

    logger.info(
        "Switchyard random-routing: strong=%s weak=%s p_strong=%.3f stats=%s",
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
# Subcommand: status / models
# ---------------------------------------------------------------------------


def _cmd_status(args: argparse.Namespace) -> None:
    """Show saved launch defaults and local harness readiness."""

    print(render_status(
        StatusRequest(
            cli_api_key=args.api_key,
            cli_base_url=args.base_url,
            provider=args.provider,
            check=args.check,
            secrets=load_secrets(),
        ),
    ))


def _cmd_models(args: argparse.Namespace) -> None:
    """List/search models from the configured OpenAI-compatible provider."""

    connectivity = resolve_provider_connectivity(
        cli_api_key=args.api_key,
        cli_base_url=args.base_url,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
        base_url_env_vars=("NVIDIA_BASE_URL", "OPENAI_BASE_URL"),
        secrets=load_secrets(),
        secrets_section_priority=(DEFAULT_PROVIDER,),
        default_provider=args.provider,
    )
    if not connectivity.api_key:
        raise SystemExit(
            "models: no API key resolved. Run `switchyard configure`, "
            "set NVIDIA_API_KEY, or pass --api-key."
        )
    model_ids = fetch_model_ids(
        base_url=connectivity.base_url,
        api_key=connectivity.api_key,
    )
    print(render_models(
        model_ids,
        ModelListRequest(
            target=args.target,
            query=args.query,
            limit=args.limit,
        ),
    ))


# ---------------------------------------------------------------------------
# Subcommand: verify {proxy,claude,codex}
# ---------------------------------------------------------------------------


# Default verify model.  Matches ``tests/offline_production_tests/conftest.py``
# (NVIDIA inference-api) so a user with secrets/secrets.json wired up can
# run ``switchyard verify proxy`` with no args at all and get a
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
    from switchyard.server.verify import verify_proxy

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
    from switchyard.server.verify import verify_claude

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
    from switchyard.server.verify import verify_codex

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
        prog="switchyard",
        description="Switchyard — chain-based LLM proxy server CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Server mode")

    # -- passthrough --
    pt = subparsers.add_parser(
        "passthrough",
        help="Direct proxy to a single OpenAI-compatible backend",
        description=(
            "Proxy requests to an OpenAI-compatible backend via the "
            "chain. Serves OpenAI Chat Completions, OpenAI Responses, "
            "and Anthropic Messages inbound formats simultaneously — "
            "format translation happens inside the chain."
        ),
    )
    # passthrough_recipe has no model override, so omit --model.
    add_common_args(pt, include_model=False)
    pt.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    _add_intake_args(pt)
    pt.set_defaults(func=_cmd_passthrough)

    # -- noop --
    noop = subparsers.add_parser(
        "noop",
        help="No-Op backend — fixed response, no LLM call (proxy benchmarking)",
        description=(
            "Start the proxy with a No-Op LLM backend that returns a fixed "
            "minimal response for every request without making any real LLM "
            "call. Use this to measure the proxy's own overhead (latency, "
            "throughput) in isolation from backend variability. Serves "
            "OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages "
            "inbound formats simultaneously.\n\n"
            "Benchmark example:\n"
            "  switchyard noop --port 4000\n"
            "  aiperf profile --model noop --url http://localhost:4000 "
            "--endpoint-type chat --streaming --concurrency 10"
        ),
    )
    add_common_args(noop, include_model=False)
    noop.set_defaults(func=_cmd_noop)

    # -- random-routing --
    rr = subparsers.add_parser(
        "random-routing",
        help="Weighted-coin routing between a strong and a weak tier",
        description=(
            "Route each request to one of two tiers via a weighted coin "
            "toss (``rng.random() < strong_probability``).  "
            "Lightweight by design — no RouteLLM Controller, no "
            "HuggingFace download, no LiteLLM dependency.  Per-tier "
            "token usage is exposed at "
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

    _backend_format_choices = [
        BackendFormat.OPENAI.value,
        BackendFormat.ANTHROPIC.value,
    ]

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
            "balanced (default).  Higher value = more strong-tier traffic. "
            ""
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
    _add_intake_args(rr)
    rr.set_defaults(func=_cmd_random_routing)

    # -- latency-service --
    ls = subparsers.add_parser(
        "latency-service",
        help="Health-aware multi-endpoint routing via the Latency Service",
        description=(
            "Route across many backend endpoints that serve the same "
            "logical model, choosing per request by the central Latency "
            "Service's health verdicts.  Tier priority is HEALTHY > "
            "UNKNOWN > DEGRADED; within the winning tier selection is "
            "inverse-latency weighted by ``last_latency_ms``.  Serves "
            "OpenAI Chat Completions, OpenAI Responses, and Anthropic "
            "Messages inbound formats simultaneously."
        ),
    )
    add_transport_args(ls)
    ls.add_argument(
        "--latency-url", type=str, default=None,
        help=(
            "Latency Service base URL "
            "(e.g. https://ih-latency-api-dev.nvidia.com).  "
            "Falls back to LATENCY_SERVICE_URL."
        ),
    )
    ls.add_argument(
        "--endpoint", action="append", default=None,
        metavar="MODEL[,base_url=URL,api_key=KEY,timeout=N]",
        help=(
            "Backend endpoint to route across, repeatable.  Leading "
            "token is the model id (must match the Latency Service's "
            "endpoint_id); optional per-endpoint overrides are "
            "base_url, api_key, and timeout.  Falls back to "
            "LATENCY_ENDPOINTS=model1,model2 (each uses the shared "
            "--api-key / --base-url)."
        ),
    )
    ls.add_argument(
        "--api-key", type=str, default=None,
        help=(
            "Shared API key for all endpoints (per-endpoint api_key "
            "overrides win).  Falls back to NVIDIA_API_KEY, then "
            "OPENAI_API_KEY."
        ),
    )
    ls.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Shared upstream base URL for all endpoints (per-endpoint "
            "base_url overrides win).  Falls back to NVIDIA_BASE_URL, "
            "then OPENAI_BASE_URL."
        ),
    )
    ls.add_argument(
        "--poll-interval-s", type=float, default=10.0,
        help="Health poll interval in seconds (default: 10.0)",
    )
    ls.add_argument(
        "--poll-timeout-s", type=float, default=5.0,
        help="Timeout for each Latency Service health call (default: 5.0)",
    )
    ls.add_argument(
        "--max-retries", type=int, default=2,
        help="Max retries on a different endpoint per request (default: 2)",
    )
    ls.set_defaults(func=_cmd_latency_service)

    # -- configure --
    cfg = subparsers.add_parser(
        "configure",
        help="Store default provider credentials and launch models",
        description=(
            "Persist user-level Switchyard defaults under "
            "~/.config/switchyard. Credentials are stored separately "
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
        "--json", action="store_true",
        help="With --show, print the raw redacted JSON snapshot",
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
        "--claude-base-url", type=str, default=None,
        help="Claude Code model endpoint override. Omit to use the default base URL.",
    )
    cfg.add_argument(
        "--claude-api-key", type=str, default=None,
        help="Claude Code model API-key override. Omit to use the default API key.",
    )
    cfg.add_argument(
        "--codex-model", type=str, default=None,
        help="Codex default model. Omit to select from GET /models.",
    )
    cfg.add_argument(
        "--codex-base-url", type=str, default=None,
        help="Codex model endpoint override. Omit to use the default base URL.",
    )
    cfg.add_argument(
        "--codex-api-key", type=str, default=None,
        help="Codex model API-key override. Omit to use the default API key.",
    )
    cfg.add_argument(
        "--claude-reasoning-effort", type=str, default=None,
        choices=_REASONING_EFFORT_CHOICES,
        help="Claude Code reasoning effort to save (default: high)",
    )
    cfg.add_argument(
        "--claude-routing", type=str, default=None,
        choices=_ROUTING_MODE_CHOICES,
        help="Claude routing mode to save: single or random",
    )
    cfg.add_argument(
        "--claude-weak-model", type=str, default=None,
        help="Claude random-routing weak model.",
    )
    cfg.add_argument(
        "--claude-weak-base-url", type=str, default=None,
        help="Claude weak-model endpoint override.",
    )
    cfg.add_argument(
        "--claude-weak-api-key", type=str, default=None,
        help="Claude weak-model API-key override.",
    )
    cfg.add_argument(
        "--claude-strong-probability", type=float, default=None,
        help="Claude random-routing probability of using the primary model.",
    )
    cfg.add_argument(
        "--codex-routing", type=str, default=None,
        choices=_ROUTING_MODE_CHOICES,
        help="Codex routing mode to save: single or random",
    )
    cfg.add_argument(
        "--codex-weak-model", type=str, default=None,
        help="Codex random-routing weak model.",
    )
    cfg.add_argument(
        "--codex-weak-base-url", type=str, default=None,
        help="Codex weak-model endpoint override.",
    )
    cfg.add_argument(
        "--codex-weak-api-key", type=str, default=None,
        help="Codex weak-model API-key override.",
    )
    cfg.add_argument(
        "--codex-strong-probability", type=float, default=None,
        help="Codex random-routing probability of using the primary model.",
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
        help="Launch Claude Code with a proxy (one terminal, one command)",
        description=(
            "Starts a proxy on an auto-picked free local port, then "
            "spawns `claude` with ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN, "
            "and ANTHROPIC_MODEL preset (ollama-style).  Proxy shuts down "
            "when claude exits.\n\n"
            "Two modes:\n"
            "  --model X   single-model passthrough — every request is "
            "rewritten to model=X and forwarded to --base-url. If omitted, "
            "the configured Claude model is used.\n"
            "  --routing random --weak-model Y  random routing between the "
            "primary model and Y. If omitted, the configured Claude route "
            "is used.\n"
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
        "--routing", type=str, default=None,
        choices=_ROUTING_MODE_CHOICES,
        help=(
            "Routing mode for this launch: single (no routing) or random. "
            "Omit to use the configured Claude default."
        ),
    )
    lc.add_argument(
        "--weak-model", type=str, default=None,
        help=(
            "Random-routing weak model for this launch. The primary/strong "
            "model comes from --model or the configured Claude model."
        ),
    )
    lc.add_argument(
        "--strong-probability", type=float, default=None,
        help=(
            "Random-routing mode: probability of picking the strong "
            "tier, in [0.0, 1.0].  Ignored when --model is used "
            "(default: configured value, or 0.5)."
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
        "--reconfigure", action="store_true",
        help="Run Claude setup before launching, even if defaults already exist",
    )
    lc.add_argument(
        "--dry-run", action="store_true",
        help="Print resolved launch settings without starting the proxy or Claude",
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
    _add_launch_intake_args(lc)
    lc.add_argument(
        "claude_args", nargs=argparse.REMAINDER,
        help="Args forwarded to claude (prefix with `--`, e.g. `-- --version`)",
    )
    lc.set_defaults(func=_cmd_launch_claude)

    # -- launch codex --
    cx = launch_sub.add_parser(
        "codex",
        help="Launch OpenAI Codex CLI with a proxy (one terminal, one command)",
        description=(
            "Starts a proxy on an auto-picked free local port, then "
            "spawns `codex` with a transient `switchyard` provider injected "
            "via repeated `-c` flags (no edits to ~/.codex/config.toml).\n\n"
            "Codex talks to the proxy via OpenAI Responses API "
            "(/v1/responses); the chain translates that to OpenAI Chat "
            "Completions for the upstream backend.  Proxy shuts down when "
            "codex exits.\n\n"
            "Routing: single rewrites every request to model=X and forwards "
            "to --base-url. Random routes between the primary model and "
            "--weak-model with --strong-probability. If omitted, the "
            "configured Codex route is used."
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
        "--routing", type=str, default=None,
        choices=_ROUTING_MODE_CHOICES,
        help=(
            "Routing mode for this launch: single (no routing) or random. "
            "Omit to use the configured Codex default."
        ),
    )
    cx.add_argument(
        "--weak-model", type=str, default=None,
        help=(
            "Random-routing weak model for this launch. The primary/strong "
            "model comes from --model or the configured Codex model."
        ),
    )
    cx.add_argument(
        "--strong-probability", type=float, default=None,
        help=(
            "Random-routing mode: probability of picking the primary model, "
            "in [0.0, 1.0]. Defaults to configured value or 0.5."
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
        "--reconfigure", action="store_true",
        help="Run Codex setup before launching, even if defaults already exist",
    )
    cx.add_argument(
        "--dry-run", action="store_true",
        help="Print resolved launch settings without starting the proxy or Codex",
    )
    cx.add_argument(
        "--port", type=int, default=None,
        help="Proxy port (default: auto-pick free port)",
    )
    cx.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    _add_launch_intake_args(cx)
    cx.add_argument(
        "codex_args", nargs=argparse.REMAINDER,
        help="Args forwarded to codex (prefix with `--`, e.g. `-- exec \"hi\"`)",
    )
    cx.set_defaults(func=_cmd_launch_codex)

    def _launch_help(args: argparse.Namespace) -> None:  # noqa: ARG001
        launch.print_help()
        raise SystemExit(1)
    launch.set_defaults(func=_launch_help)

    # -- status --
    status = subparsers.add_parser(
        "status",
        help="Show saved defaults, resolved provider, and harness readiness",
        description=(
            "Print a docs-free snapshot of Switchyard's current launcher "
            "configuration: provider/base URL, API key source, Claude/Codex "
            "route defaults, local harness binary paths, and optionally a "
            "live GET /models provider check."
        ),
    )
    status.add_argument(
        "--provider", type=str, default=None,
        help="Provider id to inspect (default: configured default provider)",
    )
    status.add_argument(
        "--base-url", type=str, default=None,
        help="One-off backend base URL override for status resolution",
    )
    status.add_argument(
        "--api-key", type=str, default=None,
        help="One-off API key override for status resolution",
    )
    status.add_argument(
        "--check", action="store_true",
        help="Also call GET /models on the resolved provider",
    )
    status.set_defaults(func=_cmd_status)

    # -- models --
    models = subparsers.add_parser(
        "models",
        help="List/search models from the configured provider",
        description=(
            "Fetch GET /models from the resolved provider and print a ranked, "
            "searchable list. Use --target claude or --target codex to apply "
            "the same ranking used by first-run setup."
        ),
    )
    models.add_argument(
        "--target", type=str, default="all",
        choices=("all", "claude", "codex"),
        help="Ranking target for model suggestions (default: all)",
    )
    models.add_argument(
        "--query", "-q", type=str, default=None,
        help="Case-insensitive substring filter",
    )
    models.add_argument(
        "--limit", type=int, default=50,
        help="Maximum models to print; set 0 for no limit (default: 50)",
    )
    models.add_argument(
        "--provider", type=str, default=None,
        help="Provider id to use (default: configured default provider)",
    )
    models.add_argument(
        "--base-url", type=str, default=None,
        help="One-off backend base URL override",
    )
    models.add_argument(
        "--api-key", type=str, default=None,
        help="One-off API key override",
    )
    models.set_defaults(func=_cmd_models)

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
            "  4. Start proxy on a free port\n"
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
    """Switchyard server CLI."""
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
