#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified CLI entry point for the ``Switchyard`` server.

Exposed as the ``switchyard`` console script.

Subcommands:
    serve           Serve a routing-profile YAML bundle as model-keyed chains.
    launch claude   Spawn Claude Code against a proxy. Single model
                    (``--model``) or full routing via ``--routing-profiles``.
                    Pair with ``--smoke`` to run a one-shot harness round-trip
                    and exit (replaces the old ``verify claude``).
    launch codex    Spawn OpenAI Codex CLI against a proxy. Same shape as
                    ``launch claude``, including ``--smoke``.
    launch openclaw Spawn OpenClaw against a proxy via a transient
                    ``openclaw.json`` workspace. Same shape as
                    ``launch claude``, including ``--smoke``.
    verify          Run the proxy + backend e2e checklist (no harness binary).
    configure       Interactive setup wizard for saved defaults. ``--show``
                    (optionally with ``--check`` for a live ``GET /models``
                    probe), ``--reset``, and ``--list-models`` are mutually-
                    exclusive introspection modes.

Examples::

    switchyard serve --routing-profiles routes.yaml --port 4000
    switchyard launch claude --model nvidia/moonshotai/kimi-k2.5
    switchyard launch claude --routing-profiles ~/.config/switchyard/profiles.yaml
    switchyard launch claude --smoke --model nvidia/moonshotai/kimi-k2.5
    switchyard launch codex  --model openai/openai/gpt-5.2
    switchyard launch codex  --model openai/openai/gpt-5.2 \\
        --routing-profiles ~/.config/switchyard/profiles.yaml
    switchyard launch codex  --smoke --model nvidia/moonshotai/kimi-k2.5
    switchyard launch openclaw --model nvidia/moonshotai/kimi-k2.5
    switchyard launch openclaw --smoke --model nvidia/moonshotai/kimi-k2.5
    switchyard verify --model openai/openai/gpt-5.2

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
)
from switchyard.cli.configure_command import (
    cmd_configure,
)
from switchyard.cli.intake_cli_config import IntakeCliConfig
from switchyard.cli.launch_command import (
    cmd_launch_claude,
    cmd_launch_codex,
    cmd_launch_openclaw,
)
from switchyard.cli.route_bundle import load_route_bundle_registry
from switchyard.lib.factories.intake_sink import (
    IntakeSinkConfig,
    IntakeSinkFactory,
)
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.server.server_util import (
    DEFAULT_SECRETS_FILE,
    add_transport_args,
    build_and_serve,
    load_secrets,
    resolve_config_with_secrets,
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


def _add_launch_deterministic_override_args(parser: argparse.ArgumentParser) -> None:
    """Attach the deterministic-trio override knobs to a ``launch`` subparser.

    Used by ``launch claude`` and ``launch codex``, where deterministic
    LLM-classifier routing is the implicit default — these flags let
    users tune the validated TB-Lite trio without writing a full
    routing-profiles YAML. They have no effect when ``--model X`` or
    ``--routing-profiles FILE`` opts the launcher out of deterministic
    mode.
    """
    parser.add_argument(
        "--weak-model",
        type=str,
        default=None,
        help=(
            "Override the weak-tier model id of the default deterministic "
            "trio. Defaults to nvidia/nvidia/nemotron-3-super-v3."
        ),
    )
    parser.add_argument(
        "--classifier-model",
        type=str,
        default=None,
        help=(
            "Override the classifier LLM. Defaults to "
            "nvidia/deepseek-ai/deepseek-v4-flash (cheap + fast + 1M "
            "context)."
        ),
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=_DETERMINISTIC_PROFILE_CHOICES,
        help=(
            "Classifier profile. Defaults to coding_agent "
            "(SIMPLE+MEDIUM→weak, COMPLEX/REASONING→strong, "
            "tool-planning escalation, high-confidence LLM alignment)."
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
            "non-abstain classification."
        ),
    )


def _add_launch_deterministic_args(parser: argparse.ArgumentParser) -> None:
    """Attach ``--deterministic`` and its override knobs to a ``launch`` subparser.

    Used by ``launch openclaw`` only, where deterministic routing is
    still opt-in via ``--deterministic``. Claude and Codex launchers
    default to deterministic and use :func:`_add_launch_deterministic_override_args`
    instead.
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
    _add_launch_deterministic_override_args(parser)


def _add_launch_plan_execute_args(parser: argparse.ArgumentParser) -> None:
    """Attach ``--plan-execute`` to a ``launch`` subparser.

    Opt-in flag for the strong-planner + weak-executor chain. Zero other
    knobs needed — the planner / executor models default to
    :meth:`PlanExecutePresets.coding_agent_default` (Azure Opus 4.6 as
    planner, NVIDIA Nemotron 3 Super v3 as executor, cadence 2). The
    existing ``--model`` flag overrides the executor when supplied —
    planner overrides go in a YAML route bundle. Mutually exclusive with
    ``--deterministic`` and ``--routing-profiles``.
    """
    parser.add_argument(
        "--plan-execute",
        action="store_true",
        help=(
            "Route via the plan-execute chain: a strong planner emits a "
            "decomposition each turn (cadence 2 by default), which is "
            "prefilled as an assistant turn so a cheap executor "
            "continues from there. Defaults are baked: Azure Opus 4.6 "
            "(planner) + NVIDIA Nemotron 3 Super v3 (executor). Use "
            "--model to override the executor; planner overrides go in "
            "a YAML route bundle. Mutually exclusive with --deterministic "
            "and --routing-profiles."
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
            "(run `nmp auth login --base-url {INTAKE_BASE_URL}` "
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


def _cmd_launch_openclaw(args: argparse.Namespace) -> None:
    cmd_launch_openclaw(args)


# ---------------------------------------------------------------------------
# Subcommand: serve
# ---------------------------------------------------------------------------


def _cmd_serve(args: argparse.Namespace) -> None:
    """Serve a profile config or legacy YAML route bundle."""
    from switchyard.cli.config.user_config import load_user_config
    from switchyard.cli.route_bundle import build_route_bundle_registry
    from switchyard_rust.components import SwitchyardConfig

    profile_config = getattr(args, "config", None)
    routing_profiles = getattr(args, "routing_profiles", None)
    if profile_config and routing_profiles:
        raise SystemExit("serve: pass either --config or --routing-profiles, not both")

    if profile_config:
        if _resolve_intake_config(args) is not None:
            raise SystemExit(
                "serve: --intake-enabled is only supported with legacy "
                "--routing-profiles in this PR"
            )
        table = SwitchyardConfig.from_path(profile_config).build()
        logger.info(
            "Switchyard profile config loaded %d route(s) from %s",
            len(table),
            profile_config,
        )
        build_and_serve(args, table, inbound_default="both")
        return

    request_processors, response_processors = _resolve_intake_processors(args)
    if routing_profiles:
        registry = load_route_bundle_registry(
            routing_profiles,
            pre_routing_request_processors=request_processors,
            extra_response_processors=response_processors,
        )
        source = routing_profiles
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


def _cmd_verify(args: argparse.Namespace) -> None:
    """Run the proxy-only verify checklist.

    Harness-driven verify modes (``verify claude`` / ``verify codex``)
    moved to ``launch claude --smoke`` / ``launch codex --smoke``;
    ``verify`` is now the leaf for the proxy-only checklist that K8s
    readiness probes and CI install gates rely on.
    """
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


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchyard",
        description="Switchyard — chain-based LLM proxy server CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Server mode")

    # -- serve --
    serve = subparsers.add_parser(
        "serve",
        help="Serve a profile config or legacy YAML route bundle",
        description=(
            "Serve a profile config through Rust SwitchyardTable. The legacy "
            "--routing-profiles route-bundle path remains available while the "
            "profile migration is staged."
        ),
    )
    add_transport_args(serve)
    _add_intake_args(serve)
    serve.add_argument(
        "--config",
        dest="config",
        default=None,
        metavar="PATH",
        help="Path to a Switchyard profile config file (YAML, JSON, or TOML).",
    )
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
        help=(
            "Print the redacted user config plus resolved provider, API-key "
            "source, and harness binary paths. Pair with --check for a live "
            "GET /models probe."
        ),
    )
    cfg_mode.add_argument(
        "--reset", action="store_true",
        help="Delete persisted user config and credentials",
    )
    cfg_mode.add_argument(
        "--list-models", action="store_true", dest="list_models",
        help=(
            "Fetch GET /models from the resolved provider and print a "
            "ranked, searchable list. Combine with --target / --query / "
            "--limit."
        ),
    )
    cfg.add_argument(
        "--json", action="store_true",
        help="With --show, print the raw redacted JSON snapshot",
    )
    cfg.add_argument(
        "--target", type=str, default="all",
        choices=("all", "provider", "claude", "codex", "openclaw"),
        help=(
            "Which defaults to configure: provider credentials only, "
            "Claude Code, Codex, OpenClaw, or all (default: all)"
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
        "--openclaw-model", type=str, default=None,
        help="OpenClaw default model. Omit to select from GET /models.",
    )
    cfg.add_argument(
        "--openclaw-base-url", type=str, default=None,
        help="OpenClaw model endpoint override. Omit to use the default base URL.",
    )
    cfg.add_argument(
        "--openclaw-api-key", type=str, default=None,
        help="OpenClaw model API-key override. Omit to use the default API key.",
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
    cfg.add_argument(
        "--query", "-q", type=str, default=None,
        help=(
            "With --list-models, case-insensitive substring filter applied "
            "to the result set."
        ),
    )
    cfg.add_argument(
        "--limit", type=int, default=50,
        help=(
            "With --list-models, cap on the number of models printed "
            "(default: 50; pass 0 for unlimited)."
        ),
    )
    cfg.add_argument(
        "--check", action="store_true",
        help=(
            "With --show, also call GET /models on the resolved provider "
            "and report pass/fail."
        ),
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
            "Default routing (no flags): LLM-classifier deterministic "
            "routing using the validated coding-agent trio (Claude Opus "
            "4.7 strong + Nemotron-3 Super weak + DeepSeek V4 Flash "
            "classifier). Opt out by passing --model X or "
            "--routing-profiles FILE.\n\n"
            "Modes:\n"
            "  (no flags)                 LLM-classifier deterministic "
            "routing — each turn is rated and dispatched to the right "
            "tier. Override tiers with --weak-model / --classifier-model "
            "/ --profile.\n"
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
        "--smoke", action="store_true",
        help=(
            "Smoke-test mode: start the proxy, run one "
            "`claude -p \"<smoke>\" --max-turns 1` round-trip, assert exit 0, "
            "and exit. Replaces the old `switchyard verify claude` "
            "subcommand. Ignores --dry-run and --routing-profiles routing "
            "complexity — uses the primary tier model for the smoke check."
        ),
    )
    lc.add_argument(
        "--port", type=int, default=None,
        help="Proxy port (default: auto-pick free port)",
    )
    lc.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    _add_launch_deterministic_override_args(lc)
    _add_launch_plan_execute_args(lc)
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
            "Default routing (no flags): LLM-classifier deterministic "
            "routing using the validated coding-agent trio (Claude Opus "
            "4.7 strong + Nemotron-3 Super weak + DeepSeek V4 Flash "
            "classifier). Opt out by passing --model X or "
            "--routing-profiles FILE.\n\n"
            "Modes:\n"
            "  (no flags)                 LLM-classifier deterministic "
            "routing — each turn is rated and dispatched to the right "
            "tier. Override tiers with --weak-model / --classifier-model "
            "/ --profile.\n"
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
        "--smoke", action="store_true",
        help=(
            "Smoke-test mode: start the proxy, run one "
            "`codex exec \"<smoke>\"` round-trip, assert exit 0, and exit. "
            "Replaces the old `switchyard verify codex` subcommand. "
            "Ignores --dry-run and --routing-profiles routing complexity — "
            "uses the primary tier model for the smoke check."
        ),
    )
    cx.add_argument(
        "--port", type=int, default=None,
        help="Proxy port (default: auto-pick free port)",
    )
    cx.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    _add_launch_deterministic_override_args(cx)
    _add_launch_plan_execute_args(cx)
    _add_launch_intake_args(cx)
    cx.add_argument(
        "codex_args", nargs=argparse.REMAINDER,
        help="Args forwarded to codex (prefix with `--`, e.g. `-- exec \"hi\"`)",
    )
    cx.set_defaults(func=_cmd_launch_codex)

    # -- launch openclaw --
    ow = launch_sub.add_parser(
        "openclaw",
        help="Launch OpenClaw with a proxy (one terminal, one command)",
        description=(
            "Starts a proxy on an auto-picked free local port, then "
            "spawns `openclaw chat` (alias for `openclaw tui --local`) "
            "against a transient OpenClaw "
            "workspace (OPENCLAW_STATE_DIR / OPENCLAW_HOME / "
            "OPENCLAW_CONFIG_PATH point at a tempdir) — the user's "
            "real ~/.openclaw/ (sessions, channels, plugins) is "
            "untouched.\n\n"
            "OpenClaw talks to the proxy via OpenAI Chat Completions "
            "(/v1/chat/completions); the proxy translates as needed for "
            "the upstream backend. Proxy and the transient workspace "
            "are torn down when openclaw exits.\n\n"
            "Two modes:\n"
            "  --model X                  single-model passthrough — every "
            "request is rewritten to model=X and forwarded to --base-url. "
            "Falls back to the configured OpenClaw model when omitted.\n"
            "  --routing-profiles PATH    serve a YAML bundle of routes "
            "(random, RouteLLM, latency-service, passthrough, …) on top of "
            "the launcher. --model becomes optional — the first YAML route "
            "is used as the initial OpenClaw model."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ow.add_argument(
        "--model", type=str, default=None,
        help=(
            "Single-model passthrough: model name on the backend "
            "(e.g. nvidia/moonshotai/kimi-k2.5). Falls back to `configure` "
            "defaults. Optional when --routing-profiles is given."
        ),
    )
    ow.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Backend base URL (default: "
            f"{_DEFAULT_INFERENCE_HUB_BASE_URL}, or NVIDIA_BASE_URL / "
            "OPENAI_BASE_URL env var)."
        ),
    )
    ow.add_argument(
        "--api-key", type=str, default=None,
        help=(
            "API key (falls back to NVIDIA_API_KEY, OPENAI_API_KEY, "
            "user config, secrets.json)"
        ),
    )
    ow.add_argument(
        "--no-model-discovery", action="store_true",
        help="First-run setup: skip GET /models and type the model manually",
    )
    ow.add_argument(
        "--routing-profiles", type=str, default=None, metavar="PATH",
        help=(
            "Path to a routing-profiles YAML file (same schema as "
            "`switchyard serve --routing-profiles`). Routes are merged on top of the "
            "launcher's auto-built registry; YAML wins on id conflict. "
            "`--model` becomes optional — the first YAML route is used as "
            "the initial OpenClaw model when no `--model` is given."
        ),
    )
    ow.add_argument(
        "--no-tui", action="store_true",
        help="First-run setup: use plain text prompts instead of the TUI selector",
    )
    ow.add_argument(
        "--reconfigure", action="store_true",
        help="Run OpenClaw setup before launching, even if defaults already exist",
    )
    ow.add_argument(
        "--dry-run", action="store_true",
        help="Print resolved launch settings without starting the proxy or OpenClaw",
    )
    ow.add_argument(
        "--port", type=int, default=None,
        help="Proxy port (default: auto-pick free port)",
    )
    ow.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    ow.add_argument(
        "--smoke", action="store_true",
        help=(
            "Smoke-test mode: start the proxy, run one openclaw round-trip "
            "(non-interactive, JSON envelope), assert exit 0, and exit. "
            "Ignores --dry-run and --routing-profiles routing complexity — "
            "uses the primary tier model for the smoke check."
        ),
    )
    _add_launch_deterministic_args(ow)
    _add_launch_plan_execute_args(ow)
    _add_launch_intake_args(ow)
    ow.add_argument(
        "openclaw_args", nargs=argparse.REMAINDER,
        help=(
            "Args forwarded to `openclaw chat` "
            "(prefix with `--`, e.g. `-- --message 'hi' --thinking high`)"
        ),
    )
    ow.set_defaults(func=_cmd_launch_openclaw)

    def _launch_help(args: argparse.Namespace) -> None:  # noqa: ARG001
        launch.print_help()
        raise SystemExit(1)
    launch.set_defaults(func=_launch_help)

    # -- verify --
    verify = subparsers.add_parser(
        "verify",
        help="Run the proxy + backend e2e checklist (smoke test for users)",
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
            "smoke tests.  For harness-driven smoke tests (spawn "
            "claude/codex/openclaw against the proxy), use "
            "`launch {claude,codex,openclaw} --smoke`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    verify.add_argument(
        "--model", type=str, default=_DEFAULT_VERIFY_MODEL,
        help=(
            "Model to verify against the backend (default: "
            f"{_DEFAULT_VERIFY_MODEL}, matches the e2e test default)."
        ),
    )
    verify.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Backend base URL (default: "
            f"{_DEFAULT_INFERENCE_HUB_BASE_URL}, or NVIDIA_BASE_URL "
            "/ OPENAI_BASE_URL env var)."
        ),
    )
    verify.add_argument(
        "--api-key", type=str, default=None,
        help=(
            "API key (falls back to NVIDIA_API_KEY, OPENAI_API_KEY, "
            "secrets.json).  No 'dummy' placeholder fallback — verify "
            "fails fast on a missing key by design."
        ),
    )
    verify.add_argument(
        "--port", type=int, default=None,
        help="Proxy port (default: auto-pick free port)",
    )
    verify.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    verify.set_defaults(func=_cmd_verify)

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
