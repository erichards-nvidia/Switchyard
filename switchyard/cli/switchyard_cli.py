#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified CLI entry point for the ``Switchyard`` server.

Exposed as the ``switchyard`` console script.

Subcommands:
    serve           Serve a routing-profile YAML bundle as model-keyed chains.
    launch claude   Spawn Claude Code against a proxy. Single model
                    (``--model``) or full routing via ``--routing-profiles``.
    launch codex    Spawn OpenAI Codex CLI against a proxy. Same shape as
                    ``launch claude``.
    verify proxy    Run the proxy-only e2e checklist (no harness binary).
    verify claude   Run the full ``claude`` e2e checklist.
    verify codex    Run the full ``codex`` e2e checklist.
    status          Show saved defaults, binary paths, and optional backend check.
    models          List/search backend models.
    configure       Interactive setup wizard for saved defaults.
    noop            Debug backend (fixed response, no LLM call).

Examples::

    switchyard serve --routing-profiles routes.yaml --port 4000
    switchyard launch claude --model nvidia/moonshotai/kimi-k2.5
    switchyard launch claude --routing-profiles ~/.config/switchyard/profiles.yaml
    switchyard launch codex  --model openai/openai/gpt-5.2
    switchyard launch codex  --model openai/openai/gpt-5.2 \\
        --routing-profiles ~/.config/switchyard/profiles.yaml
    switchyard verify proxy --model openai/openai/gpt-5.2
    switchyard verify claude --model nvidia/moonshotai/kimi-k2.5
    switchyard verify codex  --model nvidia/moonshotai/kimi-k2.5

Routing policies that used to be top-level CLI verbs (``passthrough``,
``random-routing``, ``routellm``, ``latency-service``) and launcher flags
(``--routing``, ``--weak-model``, ``--strong-probability``, ``--preset``)
are now expressed in routing-profile YAML files. The recipes
(:class:`SwitchyardRecipes`) and factories still own chain assembly;
``serve``/launch parses the YAML and instantiates the matching recipe.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass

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
from switchyard.cli.route_bundle import load_route_bundle_registry
from switchyard.cli.status import StatusRequest, render_status
from switchyard.lib.factories.intake_sink import (
    IntakeSinkConfig,
    IntakeSinkFactory,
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
    resolve_port,
)

logger = logging.getLogger(__name__)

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


_DETERMINISTIC_PROFILE_CHOICES = ("general", "coding_agent", "openclaw")


def _add_launch_deterministic_args(parser: argparse.ArgumentParser) -> None:
    """Attach ``--deterministic`` and its override knobs to a ``launch`` subparser.

    These knobs opt the launcher into the LLM-classifier deterministic
    routing chain. ``--deterministic`` is the opt-in flag; the other
    three flags are optional overrides — when omitted, the validated
    TB-Lite trio from
    :class:`DeterministicRoutingPresets.coding_agent_default` fills in.
    """
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Route via the LLM-classifier deterministic router. The "
            "classifier (DeepSeek V4 Flash by default) inspects each "
            "request and picks strong or weak per the coding-agent "
            "profile — content-aware, not a coin flip. Zero other flags "
            "needed: strong/weak/classifier default to the validated "
            "TB-Lite trio. Mutually exclusive with --routing-profiles."
        ),
    )
    parser.add_argument(
        "--weak-model",
        type=str,
        default=None,
        help=(
            "Override the weak-tier model id for --deterministic. "
            "Defaults to nvidia/deepseek-ai/evals-deepseek-v4-pro."
        ),
    )
    parser.add_argument(
        "--classifier-model",
        type=str,
        default=None,
        help=(
            "Override the classifier LLM. Defaults to "
            "nvidia/deepseek-ai/deepseek-v4-flash (cheap + fast + 1M "
            "context). Only relevant with --deterministic."
        ),
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=_DETERMINISTIC_PROFILE_CHOICES,
        help=(
            "Classifier profile. Defaults to coding_agent for both "
            "launchers (SIMPLE+MEDIUM→weak, COMPLEX/REASONING→strong, "
            "tool-planning escalation, high-confidence LLM alignment). "
            "Only relevant with --deterministic."
        ),
    )
    parser.add_argument(
        "--classifier-min-confidence",
        type=float,
        default=None,
        help=(
            "Tier-selector confidence floor in [0.0, 1.0]. Below this "
            "the classifier's decision falls back to the strong tier "
            "(fail safer, not cheaper). Defaults to 0.0 — honor every "
            "non-abstain classification. Only relevant with --deterministic."
        ),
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
# Subcommand: serve
# ---------------------------------------------------------------------------


def _cmd_serve(args: argparse.Namespace) -> None:
    """Serve a YAML route bundle as model-keyed Switchyard chains."""
    from switchyard.cli.config.user_config import load_user_config
    from switchyard.cli.route_bundle import build_route_bundle_registry

    request_processors, response_processors = _resolve_intake_processors(args)
    if args.routing_profiles:
        registry = load_route_bundle_registry(
            args.routing_profiles,
            pre_routing_request_processors=request_processors,
            extra_response_processors=response_processors,
        )
        source = args.routing_profiles
    else:
        saved = load_user_config().routing_profiles
        if not saved:
            raise SystemExit(
                "serve: no routing-profiles given. Pass --routing-profiles "
                "PATH or run `switchyard configure --routing-profiles PATH` "
                "to save one."
            )
        # Saved bundles are stored as parsed dicts, so we can skip the
        # YAML parse step and feed them straight into the dict-driven
        # entrypoint. Env-var references inside the dict expand inside
        # build_route_bundle_registry on each run.
        registry = build_route_bundle_registry(
            saved,
            pre_routing_request_processors=request_processors,
            extra_response_processors=response_processors,
        )
        source = f"<saved bundle, {len(registry.registered_models())} route(s)>"
    logger.info(
        "Switchyard route bundle loaded %d route(s) from %s",
        len(registry.registered_models()),
        source,
    )
    build_and_serve(args, registry, inbound_default="both")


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

    # -- serve --
    serve = subparsers.add_parser(
        "serve",
        help="Serve a YAML bundle of model-keyed routes",
        description=(
            "Serve a YAML route bundle. Each key under routes is an inbound "
            "model id, and each value builds its own Switchyard chain "
            "(model, passthrough, random_routing, routellm, latency_service, "
            "or noop)."
        ),
    )
    add_transport_args(serve)
    _add_intake_args(serve)
    serve.add_argument(
        "--routing-profiles",
        "-c",
        dest="routing_profiles",
        default=None,
        metavar="PATH",
        help=(
            "Path to a routing-profiles YAML file (route bundle). "
            "Falls back to the path saved by `switchyard configure "
            "--routing-profiles PATH` when omitted."
        ),
    )
    serve.add_argument(
        "--workers", "-w", type=int,
        default=int(os.environ.get("SWITCHYARD_WORKERS", "1")),
        help="Number of uvicorn worker processes (default: 1, or SWITCHYARD_WORKERS env var)",
    )
    serve.set_defaults(func=_cmd_serve)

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
        "--routing-profiles", type=str, default=None, metavar="PATH",
        dest="routing_profiles",
        help=(
            "Path to a routing-profiles YAML file to use as the default for "
            "`switchyard serve` and as the fallback for "
            "`switchyard launch claude/codex` when neither --model nor "
            "--routing-profiles is passed on the launch CLI. Pass an empty "
            "string to clear a previously saved path."
        ),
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
            "  --model X                  single-model passthrough — every "
            "request is rewritten to model=X and forwarded to --base-url. "
            "Falls back to the configured Claude model when omitted.\n"
            "  --routing-profiles PATH    serve a YAML bundle of routes "
            "(random, RouteLLM, latency-service, passthrough, …) on top of "
            "the launcher. --model becomes optional — the first YAML route "
            "is used as the initial Claude model."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    lc.add_argument(
        "--model", type=str, default=None,
        help=(
            "Single-model passthrough: model name on the backend "
            "(e.g. nvidia/moonshotai/kimi-k2.5). Falls back to `configure` "
            "defaults. Optional when --routing-profiles is given."
        ),
    )
    # Routing policies (random, classifier, latency-aware) now live in
    # routing-profile YAML files. Use `--routing-profiles PATH` to layer them
    # on top of the launcher.
    lc.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Backend base URL (default: "
            f"{_DEFAULT_INFERENCE_HUB_BASE_URL}, or NVIDIA_BASE_URL / "
            "OPENAI_BASE_URL env var)."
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
        "--no-model-discovery", action="store_true",
        help="First-run setup: skip GET /models and type the model manually",
    )
    lc.add_argument(
        "--routing-profiles", type=str, default=None, metavar="PATH",
        help=(
            "Path to a routing-profiles YAML file (same schema as "
            "`switchyard serve --routing-profiles`). Routes are merged on top of the "
            "launcher's auto-built registry; YAML wins on id conflict. "
            "`--model` becomes optional — the first YAML route is used as "
            "the initial Claude model when no `--model` is given."
        ),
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
        help="Request timeout in seconds for the backend LLM client",
    )
    _add_launch_deterministic_args(lc)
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
            "Two modes:\n"
            "  --model X                  single-model passthrough — every "
            "request is rewritten to model=X and forwarded to --base-url. "
            "Falls back to the configured Codex model when omitted.\n"
            "  --routing-profiles PATH    serve a YAML bundle of routes "
            "(random, RouteLLM, latency-service, passthrough, …) on top of "
            "the launcher. --model becomes optional — the first YAML route "
            "is used as the initial Codex model."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cx.add_argument(
        "--model", type=str, default=None,
        help=(
            "Single-model passthrough: model name on the backend "
            "(e.g. nvidia/moonshotai/kimi-k2.5). Falls back to `configure` "
            "defaults. Optional when --routing-profiles is given."
        ),
    )
    # Routing policies (random, classifier, latency-aware) now live in
    # routing-profile YAML files. Use `--routing-profiles PATH` to layer them
    # on top of the launcher.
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
        "--routing-profiles", type=str, default=None, metavar="PATH",
        help=(
            "Path to a routing-profiles YAML file (same schema as "
            "`switchyard serve --routing-profiles`). Routes are merged on top of the "
            "launcher's auto-built registry; YAML wins on id conflict. "
            "`--model` becomes optional — the first YAML route is used as "
            "the initial Codex model when no `--model` is given."
        ),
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
    _add_launch_deterministic_args(cx)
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
