# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Implement ``switchyard launch`` subcommands."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import replace
from typing import cast

from switchyard.cli.command_utils import (
    is_interactive_terminal,
    strip_forwarded_args,
)
from switchyard.cli.config.user_config import (
    DEFAULT_PROVIDER,
    PRIMARY_TIER,
    WEAK_TIER,
    LaunchRouteConfig,
    LaunchTarget,
    LaunchTierEndpointConfig,
    load_user_config,
    load_user_credentials,
    resolve_provider_connectivity,
)
from switchyard.cli.configure_command import cmd_configure
from switchyard.cli.intake_cli_config import IntakeCliConfig
from switchyard.cli.launchers.launch_intake_config import LaunchIntakeConfig
from switchyard.cli.output import format_dry_run
from switchyard.cli.routing import (
    LaunchTierConnectivity,
    build_deterministic_routing_config,
    build_plan_execute_config,
    require_route_model,
)
from switchyard.lib.backends.llm_target import BackendFormat
from switchyard.lib.factories.random_routing import (
    RandomRoutingConfig,
)
from switchyard.server.server_util import load_secrets

logger = logging.getLogger(__name__)


def _api_key_prompt_default_source(
    *,
    args: argparse.Namespace,
    api_key_env_vars: tuple[str, ...],
    resolved_api_key: str | None,
) -> str | None:
    if args.api_key or not resolved_api_key:
        return None
    for env_var in api_key_env_vars:
        if os.environ.get(env_var) == resolved_api_key:
            return f"${env_var}"
    return None


def resolve_launch_connectivity(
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


def _deterministic_mode_requested(args: argparse.Namespace) -> bool:
    """Return ``True`` when openclaw explicitly opted into deterministic routing.

    This only applies to ``launch openclaw``, which keeps ``--deterministic``
    as an opt-in flag. For ``launch claude`` / ``launch codex``, deterministic
    routing is the implicit default — use :func:`_is_deterministic_launch`
    instead, which considers configured model and routing-profiles state.
    """
    return bool(getattr(args, "deterministic", False))


def _plan_execute_mode_requested(args: argparse.Namespace) -> bool:
    """Return ``True`` when the launcher should use the plan-execute chain."""
    return bool(getattr(args, "plan_execute", False))


def _is_deterministic_launch(
    *,
    target: str,
    args: argparse.Namespace,
    route: LaunchRouteConfig | None,
    routing_profiles: str | None,
) -> bool:
    """Return ``True`` when the resolved launch will use deterministic routing.

    For ``claude`` / ``codex``: deterministic is the implicit default when
    no single-model passthrough (CLI ``--model`` or saved
    ``configured_route.model``) and no routing-profiles bundle (CLI
    ``--routing-profiles`` or saved bundle) is in play. Pass
    ``route=None`` to check before the route is resolved (e.g. inside
    :func:`launch_requirements_satisfied`); the resolver inspects
    ``args.model`` and the saved single-model config directly.

    For ``openclaw``: deterministic remains opt-in via ``--deterministic``.
    """
    if target == "openclaw":
        return _deterministic_mode_requested(args)
    if target not in ("claude", "codex"):
        return False
    if routing_profiles:
        return False
    if route is not None:
        return not route.model
    # Pre-resolution check: replicate route_from_launch_args' "args.model
    # wins, else configured_route.model" lookup without re-running the merge.
    if getattr(args, "model", None):
        return False
    target_key = cast(LaunchTarget, target)
    configured_launch = load_user_config().launch_target(target_key)
    configured_route = configured_launch.effective_route()
    return not configured_route.model


_SAVED_BUNDLE_TEMPFILES: list[str] = []


def _materialize_saved_bundle(bundle: dict[str, object]) -> str:
    """Re-serialize a saved bundle dict to a YAML tempfile and return its path.

    The launcher's downstream API takes a YAML path; saved bundles are
    stored as parsed dicts in ``config.json``. The tempfile is retained
    for the process lifetime so the launcher's per-request reads keep
    working without re-materializing each time.
    """
    import tempfile

    import yaml  # type: ignore[import-untyped]

    fd = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, prefix="switchyard-routes-",
    )
    try:
        yaml.safe_dump(bundle, fd, sort_keys=False)
    finally:
        fd.close()
    _SAVED_BUNDLE_TEMPFILES.append(fd.name)
    return fd.name


def _resolve_routing_profiles(args: argparse.Namespace) -> str | None:
    """Resolve the routing-profile YAML path for a launch.

    Precedence:
        CLI ``--routing-profiles PATH``  >  saved parsed bundle in
        ``UserConfig.routing_profiles`` (only when no ``--model`` is on
        the CLI).

    Passing ``--model X`` alone is an explicit opt-in to a single-model
    launch; the saved bundle is *not* injected on top. When the fallback
    fires we re-serialize the saved bundle to a tempfile (the launcher
    API takes a path).
    """
    cli_value = getattr(args, "routing_profiles", None)
    if cli_value:
        return cast(str, cli_value)
    if getattr(args, "model", None):
        return None
    saved = load_user_config().routing_profiles
    if not saved:
        return None
    return _materialize_saved_bundle(saved)


def launch_requirements_satisfied(
    args: argparse.Namespace,
    *,
    target: str,
    api_key_env_vars: tuple[str, ...],
) -> bool:
    if bool(getattr(args, "reconfigure", False)):
        return False
    api_key, _base_url = resolve_launch_connectivity(
        args,
        api_key_env_vars=api_key_env_vars,
    )
    routing_profiles = getattr(args, "routing_profiles", None)
    # --plan-execute is self-sufficient: the preset bundle supplies all
    # model ids — only the primary API key has to come from the user.
    # Deterministic launches are handled below via _is_deterministic_launch
    # (it covers both openclaw's explicit --deterministic and the implicit
    # claude/codex default).
    if _plan_execute_mode_requested(args):
        launch_credentials = load_user_credentials().launch_target(
            cast(LaunchTarget, target),
        )
        return bool(api_key or launch_credentials.api_key(PRIMARY_TIER))
    target_key = cast(LaunchTarget, target)
    user_config = load_user_config()
    configured_launch = user_config.launch_target(target_key)
    configured_route = configured_launch.effective_route()
    launch_credentials = load_user_credentials().launch_target(target_key)
    # Deterministic is self-sufficient: the preset bundle supplies models,
    # profile, classifier — only the primary API key has to come from the
    # user. Two ways to land here:
    #   * openclaw: user passed --deterministic (explicit opt-in).
    #   * claude/codex: no --model and no routing-profiles configured at
    #     all — deterministic is the implicit default.
    if _is_deterministic_launch(
        target=target, args=args, route=None, routing_profiles=routing_profiles,
    ):
        return bool(api_key or launch_credentials.api_key(PRIMARY_TIER))
    # --routing-profiles (CLI flag or saved top-level bundle) is self-sufficient:
    # the YAML carries every chain's credentials and the first route becomes
    # the initial agent model. The saved bundle is only consulted when no
    # --model is on the CLI (passing --model X is an explicit opt-in to a
    # single-model launch).
    if routing_profiles:
        return True
    if not args.model and user_config.routing_profiles:
        return True
    has_model = bool(args.model or configured_route.model)
    has_primary_key = bool(api_key or launch_credentials.api_key(PRIMARY_TIER))
    return has_model and has_primary_key


def maybe_bootstrap_launch_config(
    args: argparse.Namespace,
    *,
    target: str,
    api_key_env_vars: tuple[str, ...],
) -> None:
    """Run first-time interactive config when launch needs persisted defaults."""

    if launch_requirements_satisfied(
        args,
        target=target,
        api_key_env_vars=api_key_env_vars,
    ):
        return
    if not is_interactive_terminal():
        raise SystemExit(
            f"Switchyard is missing {target} launch defaults. Run "
            f"`switchyard configure --target {target}` or pass "
            f"--model and --api-key for a one-off launch."
        )

    resolved_api_key, _base_url = resolve_launch_connectivity(
        args,
        api_key_env_vars=api_key_env_vars,
    )
    print(f"Switchyard is missing {target} launch defaults. Starting setup.")
    configure_args = argparse.Namespace(
        show=False,
        reset=False,
        target=target,
        provider=DEFAULT_PROVIDER,
        base_url=args.base_url,
        api_key=args.api_key,
        prompt_default_api_key=resolved_api_key,
        prompt_default_api_key_source=_api_key_prompt_default_source(
            args=args,
            api_key_env_vars=api_key_env_vars,
            resolved_api_key=resolved_api_key,
        ),
        reuse_existing_provider=True,
        claude_model=args.model if target == "claude" else None,
        codex_model=args.model if target == "codex" else None,
        openclaw_model=args.model if target == "openclaw" else None,
        claude_base_url=None,
        claude_api_key=None,
        claude_weak_base_url=None,
        claude_weak_api_key=None,
        codex_base_url=None,
        codex_api_key=None,
        codex_weak_base_url=None,
        codex_weak_api_key=None,
        openclaw_base_url=None,
        openclaw_api_key=None,
        openclaw_weak_base_url=None,
        openclaw_weak_api_key=None,
        claude_routing=None,
        codex_routing=None,
        openclaw_routing=None,
        claude_weak_model=None,
        codex_weak_model=None,
        openclaw_weak_model=None,
        claude_strong_probability=None,
        codex_strong_probability=None,
        openclaw_strong_probability=None,
        no_model_discovery=getattr(args, "no_model_discovery", False),
        no_tui=getattr(args, "no_tui", False),
    )
    cmd_configure(configure_args)
    if not args.api_key:
        configured_api_key = load_user_credentials().api_key(DEFAULT_PROVIDER)
        if configured_api_key:
            args.api_key = configured_api_key


def route_from_launch_args(
    args: argparse.Namespace,
    configured_route: LaunchRouteConfig,
) -> LaunchRouteConfig:
    """Merge one-off launch flags onto the configured route.

    The launcher CLI no longer exposes routing-policy flags; routing
    policies live in routing-profile YAML. We always emit a single-tier
    route here. Legacy saved random routes are rejected upstream by
    :func:`_warn_if_legacy_random_config`.
    """

    model = getattr(args, "model", None) or configured_route.model
    endpoints = None
    primary_endpoint = configured_route.endpoint(PRIMARY_TIER)
    if primary_endpoint.base_url:
        endpoints = {PRIMARY_TIER: primary_endpoint}
    return LaunchRouteConfig(
        type="single",
        model=model,
        endpoints=endpoints,
    )


def route_from_random_config(config: RandomRoutingConfig) -> LaunchRouteConfig:
    """Render a random-routing config as a launcher route for summaries."""

    endpoints: dict[str, LaunchTierEndpointConfig] = {}
    if config.strong.endpoint.base_url:
        endpoints[PRIMARY_TIER] = LaunchTierEndpointConfig(
            base_url=config.strong.endpoint.base_url,
        )
    if config.weak.endpoint.base_url:
        endpoints[WEAK_TIER] = LaunchTierEndpointConfig(
            base_url=config.weak.endpoint.base_url,
        )
    return LaunchRouteConfig(
        type="random",
        model=config.strong.model,
        weak_model=config.weak.model,
        strong_probability=config.strong_probability,
        endpoints=endpoints or None,
    )


def resolve_route_tier_connectivity(
    *,
    target: str,
    route: LaunchRouteConfig,
    tier: str,
    default_api_key: str | None,
    default_base_url: str,
) -> LaunchTierConnectivity:
    credentials = load_user_credentials()
    launch_credentials = credentials.launch_target(cast(LaunchTarget, target))
    endpoint = route.endpoint(tier)
    return LaunchTierConnectivity(
        api_key=launch_credentials.api_key(tier) or default_api_key,
        base_url=endpoint.base_url or default_base_url,
    )


def require_launch_tier_key(
    *,
    target: str,
    tier: str,
    connectivity: LaunchTierConnectivity,
) -> LaunchTierConnectivity:
    if connectivity.api_key:
        return connectivity
    logger.warning(
        "No API key resolved for %s %s tier. Set --api-key, an API key env "
        "var, run `switchyard configure`, or add secrets/secrets.json. "
        "Using 'dummy' as placeholder.",
        target,
        tier,
    )
    return replace(connectivity, api_key="dummy")


def placeholder_launch_tier_key(
    connectivity: LaunchTierConnectivity,
) -> LaunchTierConnectivity:
    if connectivity.api_key:
        return connectivity
    return replace(connectivity, api_key="dummy")


def _run_launch_smoke(
    *,
    target: str,
    model: str | None,
    connectivity: LaunchTierConnectivity,
    port: int | None,
    timeout: float | None,
) -> None:
    """Dispatch the harness-driven smoke checklist and exit.

    ``--smoke`` on ``launch claude`` / ``launch codex`` / ``launch openclaw``
    runs :func:`verify_claude` / :func:`verify_codex` /
    :func:`verify_openclaw` and exits with their return code. Skips
    deterministic-routing / routing-profile materialization — the smoke
    test validates the primary-tier passthrough path, which is what the
    old ``verify {claude,codex}`` subcommands exercised.
    ``raise SystemExit(returncode)`` returns control to the user without
    spawning the interactive harness.
    """
    from switchyard.server.verify import (
        verify_claude,
        verify_codex,
        verify_openclaw,
    )

    if not model:
        raise SystemExit(
            f"launch {target} --smoke: no model resolved. Pass --model or "
            "run `switchyard configure` to set a default."
        )
    if not connectivity.api_key:
        raise SystemExit(
            f"launch {target} --smoke: no API key resolved. Set --api-key, "
            "an API key env var, or run `switchyard configure`."
        )
    verifiers = {
        "claude": verify_claude,
        "codex": verify_codex,
        "openclaw": verify_openclaw,
    }
    verifier = verifiers[target]
    raise SystemExit(verifier(
        model=model,
        base_url=connectivity.base_url,
        api_key=connectivity.api_key,
        port=port,
        timeout=timeout,
    ))


def resolve_launch_intake_config(
    args: argparse.Namespace,
    *,
    target: str,
    default_app: str,
) -> LaunchIntakeConfig | None:
    """Build launch intake config from CLI args / env, or ``None``."""
    intake = IntakeCliConfig.from_launch_args(args)
    if not intake.enabled:
        return None

    return LaunchIntakeConfig.from_resolved(
        base_url=intake.base_url,
        workspace=intake.workspace,
        api_key=intake.api_key,
        app=intake.app or default_app,
        task=intake.task or "developer-session",
        session_id=intake.session_id,
        target=target,
    )




def cmd_launch_claude(args: argparse.Namespace) -> None:
    """Start a proxy and spawn ``claude`` against it.

    Three shapes (deterministic is the default when no flags are given):

      * ``(no flags)`` — LLM-classifier strong/weak routing using the
        validated coding-agent trio (Claude Opus 4.7 + Nemotron-3 Super
        + DeepSeek V4 Flash classifier). Override individual tiers with
        ``--weak-model`` / ``--classifier-model`` / ``--profile``.
      * ``--model X`` — single-tier passthrough to X.
      * ``--routing-profiles FILE`` — YAML-driven multi-chain registry.
        ``--model`` is optional; falls back to the first YAML route.

    Random / latency-aware routing live in the YAML schema.
    """
    from switchyard.cli.launchers.claude_code_launcher import (
        launch_claude,
        launch_claude_deterministic_routing,
        launch_claude_plan_execute,
    )
    from switchyard.cli.launchers.launcher_runtime import ensure_system_ssl_trust

    # Fixes the classifier's "Connection error" failure on Linux dev hosts
    # behind a corporate SSL intercept (Python httpx uses certifi by default;
    # the intercept CA only lives in the system keystore). No-op elsewhere.
    ensure_system_ssl_trust()

    plan_execute = _plan_execute_mode_requested(args)
    # CLI --routing-profiles wins; the saved bundle in user_config is
    # consulted only when no --model is on the CLI (passing --model X is an
    # explicit opt-in to a single-model launch). When --plan-execute is set,
    # skip the saved-bundle fallback so the mutex check below only fires on
    # an *explicit* --routing-profiles CLI flag — the saved bundle is a
    # configure-time default and --plan-execute is the stronger explicit
    # choice, so it wins silently.
    routing_profiles = (
        getattr(args, "routing_profiles", None)
        if plan_execute
        else _resolve_routing_profiles(args)
    )
    if plan_execute and routing_profiles:
        raise SystemExit(
            "launch claude: --plan-execute and --routing-profiles are "
            "mutually exclusive. --plan-execute is shorthand for a "
            "built-in strong-planner/weak-executor chain; "
            "--routing-profiles loads a user YAML bundle."
        )
    if not args.dry_run and not getattr(args, "smoke", False):
        maybe_bootstrap_launch_config(
            args,
            target="claude",
            api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"),
        )
    configured_launch = load_user_config().launch_target("claude")
    configured_route = configured_launch.effective_route()
    _warn_if_legacy_random_config(configured_route, target="claude")
    route = route_from_launch_args(args, configured_route)
    # Deterministic LLM-classifier routing is the implicit default for
    # ``launch claude`` when neither single-model passthrough, a
    # routing-profiles bundle, nor --plan-execute is in play.
    deterministic = not plan_execute and _is_deterministic_launch(
        target="claude", args=args, route=route, routing_profiles=routing_profiles,
    )
    if (
        not deterministic
        and not plan_execute
        and not (routing_profiles and not route.model)
    ):
        require_route_model(route, target="claude")

    api_key, base_url = resolve_launch_connectivity(
        args,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"),
    )
    primary_connectivity = resolve_route_tier_connectivity(
        target="claude",
        route=route,
        tier=PRIMARY_TIER,
        default_api_key=api_key,
        default_base_url=base_url,
    )
    weak_connectivity = resolve_route_tier_connectivity(
        target="claude",
        route=route,
        tier=WEAK_TIER,
        default_api_key=api_key,
        default_base_url=base_url,
    )
    claude_args = strip_forwarded_args(args.claude_args)

    if getattr(args, "smoke", False):
        _run_launch_smoke(
            target="claude",
            model=route.model,
            connectivity=primary_connectivity,
            port=args.port,
            timeout=args.timeout,
        )

    if args.dry_run:
        dry_run_classifier_model: str | None = None
        dry_run_profile: str | None = None
        dry_run_min_confidence: float | None = None
        dry_run_planner_model: str | None = None
        dry_run_cadence_n: int | None = None
        dry_run_route = route
        if deterministic:
            deterministic_config = build_deterministic_routing_config(
                LaunchRouteConfig(
                    type="deterministic",
                    model=getattr(args, "model", None),
                    weak_model=getattr(args, "weak_model", None),
                ),
                primary=placeholder_launch_tier_key(primary_connectivity),
                weak=placeholder_launch_tier_key(weak_connectivity),
                classifier_model=getattr(args, "classifier_model", None),
                profile_name=getattr(args, "profile", None),
                classifier_min_confidence=getattr(
                    args, "classifier_min_confidence", None,
                ),
                backend_format=BackendFormat.OPENAI,
                timeout=args.timeout,
            )
            dry_run_route = LaunchRouteConfig(
                type="deterministic",
                model=deterministic_config.strong.model,
                weak_model=deterministic_config.weak.model,
            )
            dry_run_classifier_model = deterministic_config.classifier.model
            dry_run_profile = deterministic_config.profile_name
            dry_run_min_confidence = deterministic_config.classifier_min_confidence
        elif plan_execute:
            plan_execute_config = build_plan_execute_config(
                LaunchRouteConfig(
                    type="plan_execute",
                    model=getattr(args, "model", None),
                ),
                primary=placeholder_launch_tier_key(primary_connectivity),
                backend_format=BackendFormat.OPENAI,
                timeout=args.timeout,
            )
            dry_run_route = LaunchRouteConfig(
                type="plan_execute",
                model=plan_execute_config.executor.model,
            )
            dry_run_planner_model = plan_execute_config.planner.model
            dry_run_cadence_n = plan_execute_config.cadence_n
        print(format_dry_run(
            target="claude",
            route=dry_run_route,
            base_url=primary_connectivity.base_url,
            api_key_set=bool(primary_connectivity.api_key),
            port=args.port,
            timeout=args.timeout,
            forwarded_args=claude_args,
            classifier_model=dry_run_classifier_model,
            profile=dry_run_profile,
            classifier_min_confidence=dry_run_min_confidence,
            planner_model=dry_run_planner_model,
            cadence_n=dry_run_cadence_n,
        ))
        return

    intake = resolve_launch_intake_config(
        args, target="claude", default_app="claude-code-switchyard",
    )

    if plan_execute:
        primary_connectivity = require_launch_tier_key(
            target="claude",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        plan_execute_config = build_plan_execute_config(
            LaunchRouteConfig(
                type="plan_execute",
                model=getattr(args, "model", None),
            ),
            primary=primary_connectivity,
            backend_format=BackendFormat.OPENAI,
            timeout=args.timeout,
        )
        raise SystemExit(launch_claude_plan_execute(
            config=plan_execute_config,
            port=args.port,
            claude_args=claude_args,
            intake=intake,
            discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
        ))

    if deterministic:
        primary_connectivity = require_launch_tier_key(
            target="claude",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        weak_connectivity = placeholder_launch_tier_key(weak_connectivity)
        deterministic_config = build_deterministic_routing_config(
            LaunchRouteConfig(
                type="deterministic",
                model=getattr(args, "model", None),
                weak_model=getattr(args, "weak_model", None),
            ),
            primary=primary_connectivity,
            weak=weak_connectivity,
            classifier_model=getattr(args, "classifier_model", None),
            profile_name=getattr(args, "profile", None),
            classifier_min_confidence=getattr(
                args, "classifier_min_confidence", None,
            ),
            backend_format=BackendFormat.OPENAI,
            timeout=args.timeout,
        )
        raise SystemExit(launch_claude_deterministic_routing(
            config=deterministic_config,
            port=args.port,
            claude_args=claude_args,
            intake=intake,
            discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
        ))

    if routing_profiles and not route.model:
        from switchyard.cli.route_bundle import load_route_bundle_registry
        yaml_reg = load_route_bundle_registry(routing_profiles)
        if not yaml_reg.registered_models():
            raise SystemExit(
                "launch claude: --routing-profiles file has no routes; pass "
                "--model or add at least one route."
            )
        initial = yaml_reg.registered_models()[0]
    else:
        primary_connectivity = require_launch_tier_key(
            target="claude",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        initial = require_route_model(route, target="claude")
    raise SystemExit(launch_claude(
        model=initial,
        base_url=primary_connectivity.base_url or "",
        api_key=primary_connectivity.api_key or "dummy",
        port=args.port,
        timeout=args.timeout,
        claude_args=claude_args,
        intake=intake,
        routing_profiles=routing_profiles,
    ))


def cmd_launch_codex(args: argparse.Namespace) -> None:
    """Start a proxy and spawn ``codex`` against it.

    Same shape as :func:`cmd_launch_claude`: deterministic is the
    default when no flags are given; ``--model X`` or
    ``--routing-profiles FILE`` opts out.
    """
    from switchyard.cli.launchers.codex_cli_launcher import (
        launch_codex,
        launch_codex_deterministic_routing,
        launch_codex_plan_execute,
    )
    from switchyard.cli.launchers.launcher_runtime import ensure_system_ssl_trust

    ensure_system_ssl_trust()

    plan_execute = _plan_execute_mode_requested(args)
    # CLI --routing-profiles wins; the saved bundle in user_config is
    # consulted only when no --model is on the CLI (passing --model X is an
    # explicit opt-in to a single-model launch). When --plan-execute is set,
    # skip the saved-bundle fallback so the mutex check below only fires on
    # an *explicit* --routing-profiles CLI flag.
    routing_profiles = (
        getattr(args, "routing_profiles", None)
        if plan_execute
        else _resolve_routing_profiles(args)
    )
    if plan_execute and routing_profiles:
        raise SystemExit(
            "launch codex: --plan-execute and --routing-profiles are "
            "mutually exclusive."
        )
    if not args.dry_run and not getattr(args, "smoke", False):
        maybe_bootstrap_launch_config(
            args,
            target="codex",
            api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
        )
    configured_launch = load_user_config().launch_target("codex")
    configured_route = configured_launch.effective_route()
    _warn_if_legacy_random_config(configured_route, target="codex")
    route = route_from_launch_args(args, configured_route)
    # Deterministic LLM-classifier routing is the implicit default for
    # ``launch codex`` when neither single-model passthrough, a
    # routing-profiles bundle, nor --plan-execute is in play.
    deterministic = not plan_execute and _is_deterministic_launch(
        target="codex", args=args, route=route, routing_profiles=routing_profiles,
    )
    if (
        not deterministic
        and not plan_execute
        and not (routing_profiles and not route.model)
    ):
        require_route_model(route, target="codex")

    api_key, base_url = resolve_launch_connectivity(
        args, api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
    )
    primary_connectivity = resolve_route_tier_connectivity(
        target="codex",
        route=route,
        tier=PRIMARY_TIER,
        default_api_key=api_key,
        default_base_url=base_url,
    )
    weak_connectivity = resolve_route_tier_connectivity(
        target="codex",
        route=route,
        tier=WEAK_TIER,
        default_api_key=api_key,
        default_base_url=base_url,
    )
    codex_args = strip_forwarded_args(args.codex_args)

    if getattr(args, "smoke", False):
        _run_launch_smoke(
            target="codex",
            model=route.model,
            connectivity=primary_connectivity,
            port=args.port,
            timeout=args.timeout,
        )

    if args.dry_run:
        dry_run_classifier_model: str | None = None
        dry_run_profile: str | None = None
        dry_run_min_confidence: float | None = None
        dry_run_planner_model: str | None = None
        dry_run_cadence_n: int | None = None
        dry_run_route = route
        if deterministic:
            deterministic_config = build_deterministic_routing_config(
                LaunchRouteConfig(
                    type="deterministic",
                    model=getattr(args, "model", None),
                    weak_model=getattr(args, "weak_model", None),
                ),
                primary=placeholder_launch_tier_key(primary_connectivity),
                weak=placeholder_launch_tier_key(weak_connectivity),
                classifier_model=getattr(args, "classifier_model", None),
                profile_name=getattr(args, "profile", None),
                classifier_min_confidence=getattr(
                    args, "classifier_min_confidence", None,
                ),
                backend_format=BackendFormat.OPENAI,
                timeout=args.timeout,
            )
            dry_run_route = LaunchRouteConfig(
                type="deterministic",
                model=deterministic_config.strong.model,
                weak_model=deterministic_config.weak.model,
            )
            dry_run_classifier_model = deterministic_config.classifier.model
            dry_run_profile = deterministic_config.profile_name
            dry_run_min_confidence = deterministic_config.classifier_min_confidence
        elif plan_execute:
            plan_execute_config = build_plan_execute_config(
                LaunchRouteConfig(
                    type="plan_execute",
                    model=getattr(args, "model", None),
                ),
                primary=placeholder_launch_tier_key(primary_connectivity),
                backend_format=BackendFormat.OPENAI,
                timeout=args.timeout,
            )
            dry_run_route = LaunchRouteConfig(
                type="plan_execute",
                model=plan_execute_config.executor.model,
            )
            dry_run_planner_model = plan_execute_config.planner.model
            dry_run_cadence_n = plan_execute_config.cadence_n
        print(format_dry_run(
            target="codex",
            route=dry_run_route,
            base_url=primary_connectivity.base_url,
            api_key_set=bool(primary_connectivity.api_key),
            port=args.port,
            timeout=args.timeout,
            forwarded_args=codex_args,
            classifier_model=dry_run_classifier_model,
            profile=dry_run_profile,
            classifier_min_confidence=dry_run_min_confidence,
            planner_model=dry_run_planner_model,
            cadence_n=dry_run_cadence_n,
        ))
        return

    intake = resolve_launch_intake_config(
        args, target="codex", default_app="codex-switchyard",
    )

    if plan_execute:
        primary_connectivity = require_launch_tier_key(
            target="codex",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        plan_execute_config = build_plan_execute_config(
            LaunchRouteConfig(
                type="plan_execute",
                model=getattr(args, "model", None),
            ),
            primary=primary_connectivity,
            backend_format=BackendFormat.OPENAI,
            timeout=args.timeout,
        )
        raise SystemExit(launch_codex_plan_execute(
            config=plan_execute_config,
            port=args.port,
            codex_args=codex_args,
            intake=intake,
            discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
        ))

    if deterministic:
        primary_connectivity = require_launch_tier_key(
            target="codex",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        weak_connectivity = placeholder_launch_tier_key(weak_connectivity)
        deterministic_config = build_deterministic_routing_config(
            LaunchRouteConfig(
                type="deterministic",
                model=getattr(args, "model", None),
                weak_model=getattr(args, "weak_model", None),
            ),
            primary=primary_connectivity,
            weak=weak_connectivity,
            classifier_model=getattr(args, "classifier_model", None),
            profile_name=getattr(args, "profile", None),
            classifier_min_confidence=getattr(
                args, "classifier_min_confidence", None,
            ),
            backend_format=BackendFormat.OPENAI,
            timeout=args.timeout,
        )
        raise SystemExit(launch_codex_deterministic_routing(
            config=deterministic_config,
            port=args.port,
            codex_args=codex_args,
            intake=intake,
            discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
        ))

    if routing_profiles and not route.model:
        from switchyard.cli.route_bundle import load_route_bundle_registry
        yaml_reg = load_route_bundle_registry(routing_profiles)
        if not yaml_reg.registered_models():
            raise SystemExit(
                "launch codex: --routing-profiles file has no routes; pass "
                "--model or add at least one route."
            )
        initial = yaml_reg.registered_models()[0]
    else:
        primary_connectivity = require_launch_tier_key(
            target="codex",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        initial = require_route_model(route, target="codex")
    raise SystemExit(launch_codex(
        model=initial,
        base_url=primary_connectivity.base_url or "",
        api_key=primary_connectivity.api_key or "dummy",
        port=args.port,
        timeout=args.timeout,
        codex_args=codex_args,
        intake=intake,
        routing_profiles=routing_profiles,
    ))


def cmd_launch_openclaw(args: argparse.Namespace) -> None:
    """Start a proxy and spawn ``openclaw chat`` against it.

    Same shape as :func:`cmd_launch_claude` / :func:`cmd_launch_codex`:
    single ``--model``, ``--routing-profiles FILE``, or
    ``--deterministic``. The launcher writes a transient
    ``openclaw.json`` in a tempdir and points OpenClaw at it via
    ``OPENCLAW_STATE_DIR`` / ``OPENCLAW_HOME`` / ``OPENCLAW_CONFIG_PATH``
    — the user's real ``~/.openclaw/`` (sessions, channels, plugins)
    stays untouched.

    ``--smoke`` dispatches to :func:`verify_openclaw` and exits with its
    return code — same shape as ``launch claude/codex --smoke``.
    """
    from switchyard.cli.launchers.launcher_runtime import ensure_system_ssl_trust
    from switchyard.cli.launchers.openclaw_launcher import (
        launch_openclaw,
        launch_openclaw_deterministic_routing,
        launch_openclaw_plan_execute,
    )

    ensure_system_ssl_trust()

    deterministic = _deterministic_mode_requested(args)
    plan_execute = _plan_execute_mode_requested(args)
    if deterministic and plan_execute:
        raise SystemExit(
            "launch openclaw: --deterministic and --plan-execute are "
            "mutually exclusive."
        )
    routing_profiles = (
        getattr(args, "routing_profiles", None)
        if (deterministic or plan_execute)
        else _resolve_routing_profiles(args)
    )
    if deterministic and routing_profiles:
        raise SystemExit(
            "launch openclaw: --deterministic and --routing-profiles are "
            "mutually exclusive."
        )
    if plan_execute and routing_profiles:
        raise SystemExit(
            "launch openclaw: --plan-execute and --routing-profiles are "
            "mutually exclusive."
        )
    if not args.dry_run and not getattr(args, "smoke", False):
        maybe_bootstrap_launch_config(
            args,
            target="openclaw",
            api_key_env_vars=(
                "NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
            ),
        )
    configured_launch = load_user_config().launch_target("openclaw")
    configured_route = configured_launch.effective_route()
    _warn_if_legacy_random_config(configured_route, target="openclaw")
    route = route_from_launch_args(args, configured_route)
    if (
        not deterministic
        and not plan_execute
        and not (routing_profiles and not route.model)
    ):
        require_route_model(route, target="openclaw")

    api_key, base_url = resolve_launch_connectivity(
        args, api_key_env_vars=(
            "NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
        ),
    )
    primary_connectivity = resolve_route_tier_connectivity(
        target="openclaw",
        route=route,
        tier=PRIMARY_TIER,
        default_api_key=api_key,
        default_base_url=base_url,
    )
    weak_connectivity = resolve_route_tier_connectivity(
        target="openclaw",
        route=route,
        tier=WEAK_TIER,
        default_api_key=api_key,
        default_base_url=base_url,
    )
    openclaw_args = strip_forwarded_args(args.openclaw_args)

    if getattr(args, "smoke", False):
        _run_launch_smoke(
            target="openclaw",
            model=route.model,
            connectivity=primary_connectivity,
            port=args.port,
            timeout=args.timeout,
        )

    if args.dry_run:
        dry_run_classifier_model: str | None = None
        dry_run_profile: str | None = None
        dry_run_min_confidence: float | None = None
        dry_run_planner_model: str | None = None
        dry_run_cadence_n: int | None = None
        dry_run_route = route
        if deterministic:
            deterministic_config = build_deterministic_routing_config(
                LaunchRouteConfig(
                    type="deterministic",
                    model=getattr(args, "model", None),
                    weak_model=getattr(args, "weak_model", None),
                ),
                primary=placeholder_launch_tier_key(primary_connectivity),
                weak=placeholder_launch_tier_key(weak_connectivity),
                classifier_model=getattr(args, "classifier_model", None),
                profile_name=getattr(args, "profile", None),
                classifier_min_confidence=getattr(
                    args, "classifier_min_confidence", None,
                ),
                backend_format=BackendFormat.OPENAI,
                timeout=args.timeout,
            )
            dry_run_route = LaunchRouteConfig(
                type="deterministic",
                model=deterministic_config.strong.model,
                weak_model=deterministic_config.weak.model,
            )
            dry_run_classifier_model = deterministic_config.classifier.model
            dry_run_profile = deterministic_config.profile_name
            dry_run_min_confidence = deterministic_config.classifier_min_confidence
        elif plan_execute:
            plan_execute_config = build_plan_execute_config(
                LaunchRouteConfig(
                    type="plan_execute",
                    model=getattr(args, "model", None),
                ),
                primary=placeholder_launch_tier_key(primary_connectivity),
                backend_format=BackendFormat.OPENAI,
                timeout=args.timeout,
            )
            dry_run_route = LaunchRouteConfig(
                type="plan_execute",
                model=plan_execute_config.executor.model,
            )
            dry_run_planner_model = plan_execute_config.planner.model
            dry_run_cadence_n = plan_execute_config.cadence_n
        print(format_dry_run(
            target="openclaw",
            route=dry_run_route,
            base_url=primary_connectivity.base_url,
            api_key_set=bool(primary_connectivity.api_key),
            port=args.port,
            timeout=args.timeout,
            forwarded_args=openclaw_args,
            classifier_model=dry_run_classifier_model,
            profile=dry_run_profile,
            classifier_min_confidence=dry_run_min_confidence,
            planner_model=dry_run_planner_model,
            cadence_n=dry_run_cadence_n,
        ))
        return

    intake = resolve_launch_intake_config(
        args, target="openclaw", default_app="openclaw-switchyard",
    )

    if plan_execute:
        primary_connectivity = require_launch_tier_key(
            target="openclaw",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        plan_execute_config = build_plan_execute_config(
            LaunchRouteConfig(
                type="plan_execute",
                model=getattr(args, "model", None),
            ),
            primary=primary_connectivity,
            backend_format=BackendFormat.OPENAI,
            timeout=args.timeout,
        )
        raise SystemExit(launch_openclaw_plan_execute(
            config=plan_execute_config,
            port=args.port,
            openclaw_args=openclaw_args,
            intake=intake,
            discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
        ))

    if deterministic:
        primary_connectivity = require_launch_tier_key(
            target="openclaw",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        weak_connectivity = placeholder_launch_tier_key(weak_connectivity)
        deterministic_config = build_deterministic_routing_config(
            LaunchRouteConfig(
                type="deterministic",
                model=getattr(args, "model", None),
                weak_model=getattr(args, "weak_model", None),
            ),
            primary=primary_connectivity,
            weak=weak_connectivity,
            classifier_model=getattr(args, "classifier_model", None),
            profile_name=getattr(args, "profile", None),
            classifier_min_confidence=getattr(
                args, "classifier_min_confidence", None,
            ),
            backend_format=BackendFormat.OPENAI,
            timeout=args.timeout,
        )
        raise SystemExit(launch_openclaw_deterministic_routing(
            config=deterministic_config,
            port=args.port,
            openclaw_args=openclaw_args,
            intake=intake,
            discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
        ))

    if routing_profiles and not route.model:
        from switchyard.cli.route_bundle import load_route_bundle_registry
        yaml_reg = load_route_bundle_registry(routing_profiles)
        if not yaml_reg.registered_models():
            raise SystemExit(
                "launch openclaw: --routing-profiles file has no routes; "
                "pass --model or add at least one route."
            )
        initial = yaml_reg.registered_models()[0]
    else:
        primary_connectivity = require_launch_tier_key(
            target="openclaw",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        initial = require_route_model(route, target="openclaw")
    raise SystemExit(launch_openclaw(
        model=initial,
        base_url=primary_connectivity.base_url or "",
        api_key=primary_connectivity.api_key or "dummy",
        port=args.port,
        timeout=args.timeout,
        openclaw_args=openclaw_args,
        intake=intake,
        routing_profiles=routing_profiles,
    ))


def _warn_if_legacy_random_config(
    route: LaunchRouteConfig, *, target: str,
) -> None:
    """Surface a clear error when saved config is still on random-routing.

    The ``random-routing`` CLI subcommand and ``--routing random`` /
    ``--preset`` / ``--weak-model`` launcher flags were removed; routing
    policies live in routing-profile YAML files. Saved configs from
    earlier versions may still declare ``route.type = "random"``; bail
    with a recovery hint instead of silently launching the wrong shape.
    """
    if route.type != "random":
        return
    raise SystemExit(
        f"launch {target}: saved config has route.type=\"random\" but\n"
        "random-routing CLI flags have been removed. Express your routing\n"
        "policy as a routing-profile YAML and pass it via\n"
        "  --routing-profiles PATH\n"
        "or run `switchyard configure` to reset the saved route to single.\n"
        "See `switchyard serve --help` and the docs for the YAML schema."
    )


__all__ = [
    "cmd_launch_claude",
    "cmd_launch_codex",
    "cmd_launch_openclaw",
    "launch_requirements_satisfied",
    "maybe_bootstrap_launch_config",
    "resolve_launch_connectivity",
    "resolve_launch_intake_config",
    "resolve_route_tier_connectivity",
    "route_from_launch_args",
    "route_from_random_config",
]
