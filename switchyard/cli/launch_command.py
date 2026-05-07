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
    REASONING_EFFORT_CHOICES,
    is_interactive_terminal,
    parse_probability,
    parse_reasoning_effort,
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
    build_random_routing_config,
    require_route_model,
)
from switchyard.lib.factories.random_routing import (
    RandomRoutingConfig,
    RandomRoutingPresets,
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
    if target == "claude":
        configured_launch = load_user_config().launch_target("claude")
        configured_route = configured_launch.effective_route()
        launch_credentials = load_user_credentials().launch_target("claude")
        if getattr(args, "preset", None):
            return bool(api_key)
        requested_random = (
            getattr(args, "routing", None) == "random"
            or bool(getattr(args, "weak_model", None))
        )
        route_type = (
            getattr(args, "routing", None)
            or ("random" if requested_random else configured_route.type)
        )
        has_model = bool(args.model or args.preset or configured_route.model)
        has_weak_model = bool(
            getattr(args, "weak_model", None) or configured_route.weak_model
        )
        has_primary_key = bool(api_key or launch_credentials.api_key(PRIMARY_TIER))
        has_weak_key = bool(api_key or launch_credentials.api_key(WEAK_TIER))
        return (
            has_model
            and has_primary_key
            and (route_type != "random" or (has_weak_model and has_weak_key))
        )
    configured_launch = load_user_config().launch_target("codex")
    configured_route = configured_launch.effective_route()
    launch_credentials = load_user_credentials().launch_target("codex")
    requested_random = (
        getattr(args, "routing", None) == "random"
        or bool(getattr(args, "weak_model", None))
    )
    route_type = (
        getattr(args, "routing", None)
        or ("random" if requested_random else configured_route.type)
    )
    has_model = bool(args.model or configured_route.model)
    has_weak_model = bool(
        getattr(args, "weak_model", None) or configured_route.weak_model
    )
    has_primary_key = bool(api_key or launch_credentials.api_key(PRIMARY_TIER))
    has_weak_key = bool(api_key or launch_credentials.api_key(WEAK_TIER))
    return (
        has_model
        and has_primary_key
        and (route_type != "random" or (has_weak_model and has_weak_key))
    )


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
        one_off = (
            "--model/--preset and --api-key"
            if target == "claude" else "--model and --api-key"
        )
        raise SystemExit(
            f"Switchyard is missing {target} launch defaults. Run "
            f"`switchyard configure --target {target}` or pass "
            f"{one_off} for a one-off launch."
        )

    resolved_api_key, _base_url = resolve_launch_connectivity(
        args,
        api_key_env_vars=api_key_env_vars,
    )
    print(f"Switchyard is missing {target} launch defaults. Starting setup.")
    configure_args = argparse.Namespace(
        show=False,
        reset=False,
        target="provider" if target == "claude" and args.preset else target,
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
        claude_model=args.model if target == "claude" and not args.preset else None,
        codex_model=args.model if target == "codex" else None,
        claude_base_url=None,
        claude_api_key=None,
        claude_weak_base_url=None,
        claude_weak_api_key=None,
        codex_base_url=None,
        codex_api_key=None,
        codex_weak_base_url=None,
        codex_weak_api_key=None,
        claude_routing=getattr(args, "routing", None) if target == "claude" else None,
        codex_routing=getattr(args, "routing", None) if target == "codex" else None,
        claude_weak_model=(
            getattr(args, "weak_model", None) if target == "claude" else None
        ),
        codex_weak_model=(
            getattr(args, "weak_model", None) if target == "codex" else None
        ),
        claude_strong_probability=getattr(args, "strong_probability", None),
        codex_strong_probability=getattr(args, "strong_probability", None),
        claude_reasoning_effort=getattr(args, "reasoning_effort", None),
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
    """Merge one-off launch flags onto the configured route."""

    requested_random = bool(getattr(args, "weak_model", None))
    route_type = (
        getattr(args, "routing", None)
        or ("random" if requested_random else configured_route.type)
    )
    model = getattr(args, "model", None) or configured_route.model
    weak_model = getattr(args, "weak_model", None) or configured_route.weak_model
    strong_probability = (
        getattr(args, "strong_probability", None)
        if getattr(args, "strong_probability", None) is not None
        else configured_route.strong_probability
    )
    reasoning_effort = (
        getattr(args, "reasoning_effort", None)
        or configured_route.reasoning_effort
    )

    if route_type == "single":
        endpoints = None
        primary_endpoint = configured_route.endpoint(PRIMARY_TIER)
        if primary_endpoint.base_url:
            endpoints = {PRIMARY_TIER: primary_endpoint}
        return LaunchRouteConfig(
            type="single",
            model=model,
            reasoning_effort=reasoning_effort,
            endpoints=endpoints,
        )

    return LaunchRouteConfig(
        type="random",
        model=model,
        weak_model=weak_model,
        strong_probability=parse_probability(strong_probability),
        reasoning_effort=reasoning_effort,
        weak_reasoning_effort=configured_route.weak_reasoning_effort,
        endpoints=configured_route.endpoints,
    )


def route_from_random_config(config: RandomRoutingConfig) -> LaunchRouteConfig:
    """Render a random-routing config as a launcher route for summaries."""

    endpoints: dict[str, LaunchTierEndpointConfig] = {}
    if config.strong.base_url:
        endpoints[PRIMARY_TIER] = LaunchTierEndpointConfig(
            base_url=config.strong.base_url,
        )
    if config.weak.base_url:
        endpoints[WEAK_TIER] = LaunchTierEndpointConfig(base_url=config.weak.base_url)
    return LaunchRouteConfig(
        type="random",
        model=config.strong.model,
        weak_model=config.weak.model,
        strong_probability=config.strong_probability,
        reasoning_effort=(
            config.strong.tuning.reasoning_effort.value
            if config.strong.tuning.reasoning_effort else None
        ),
        weak_reasoning_effort=(
            config.weak.tuning.reasoning_effort.value
            if config.weak.tuning.reasoning_effort else None
        ),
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
    """Start a proxy and spawn ``claude`` against it."""

    from switchyard.cli.launchers.claude_code_launcher import (
        launch_claude,
        launch_claude_random_routing,
    )

    if args.model and args.preset:
        raise SystemExit(
            "launch claude: --model and --preset are mutually exclusive. "
            "Use --model <name> for single-model passthrough, or "
            "--preset <id> for random routing."
        )
    if args.preset and (args.routing or args.weak_model):
        raise SystemExit(
            "launch claude: --preset cannot be combined with --routing "
            "or --weak-model."
        )
    if not args.dry_run:
        maybe_bootstrap_launch_config(
            args,
            target="claude",
            api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"),
        )
    configured_launch = load_user_config().launch_target("claude")
    configured_route = configured_launch.effective_route()
    route = route_from_launch_args(args, configured_route)
    if not args.preset:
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
    api_key_set = (
        bool(api_key)
        if args.preset
        else bool(primary_connectivity.api_key)
        and (route.type != "random" or bool(weak_connectivity.api_key))
    )
    claude_args = strip_forwarded_args(args.claude_args)

    if args.dry_run:
        dry_run_route = route
        if args.preset:
            factory = RandomRoutingPresets.get(args.preset)
            if base_url:
                config = factory(
                    api_key=api_key,
                    base_url=base_url,
                    strong_probability=parse_probability(args.strong_probability),
                )
            else:
                config = factory(
                    api_key=api_key,
                    strong_probability=parse_probability(args.strong_probability),
                )
            dry_run_route = route_from_random_config(config)
        elif route.type == "random":
            build_random_routing_config(
                route,
                primary=placeholder_launch_tier_key(primary_connectivity),
                weak=placeholder_launch_tier_key(weak_connectivity),
                timeout=args.timeout,
            )
        print(format_dry_run(
            target="claude",
            route=dry_run_route,
            base_url=base_url if args.preset else primary_connectivity.base_url,
            api_key_set=api_key_set,
            port=args.port,
            timeout=args.timeout,
            forwarded_args=claude_args,
        ))
        return

    if args.preset and not api_key:
        logger.warning(
            "No API key resolved. Set --api-key, NVIDIA_API_KEY, OPENAI_API_KEY, "
            "run `switchyard configure`, or add secrets/secrets.json. "
            "Using 'dummy' as placeholder.",
        )
        api_key = "dummy"

    reasoning_effort_raw = route.reasoning_effort
    try:
        reasoning_effort = (
            parse_reasoning_effort(reasoning_effort_raw)
            if reasoning_effort_raw else None
        )
    except ValueError as exc:
        raise SystemExit(
            "launch claude: reasoning effort must be one of "
            f"{', '.join(REASONING_EFFORT_CHOICES)}."
        ) from exc

    intake = resolve_launch_intake_config(
        args, target="claude", default_app="claude-code-switchyard",
    )

    if not args.preset and route.type == "single":
        primary_connectivity = require_launch_tier_key(
            target="claude",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        raise SystemExit(launch_claude(
            model=require_route_model(route, target="claude"),
            base_url=primary_connectivity.base_url,
            api_key=primary_connectivity.api_key or "dummy",
            port=args.port,
            timeout=args.timeout,
            reasoning_effort=reasoning_effort,
            claude_args=claude_args,
            intake=intake,
        ))

    if route.type == "random" and not args.preset:
        primary_connectivity = require_launch_tier_key(
            target="claude",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        weak_connectivity = require_launch_tier_key(
            target="claude",
            tier=WEAK_TIER,
            connectivity=weak_connectivity,
        )
        config = build_random_routing_config(
            route,
            primary=primary_connectivity,
            weak=weak_connectivity,
            timeout=args.timeout,
        )
        raise SystemExit(launch_claude_random_routing(
            config=config,
            port=args.port,
            claude_args=claude_args,
            intake=intake,
            discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
        ))

    factory = RandomRoutingPresets.get(args.preset)
    if base_url:
        config = factory(
            api_key=api_key,
            base_url=base_url,
            strong_probability=parse_probability(args.strong_probability),
        )
    else:
        config = factory(
            api_key=api_key,
            strong_probability=parse_probability(args.strong_probability),
        )

    logger.info(
        "launch claude: random-routing preset=%s strong=%s weak=%s p_strong=%.3f",
        args.preset,
        config.strong.model,
        config.weak.model,
        config.strong_probability,
    )
    raise SystemExit(launch_claude_random_routing(
        config=config,
        port=args.port,
        claude_args=claude_args,
        intake=intake,
        discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
    ))


def cmd_launch_codex(args: argparse.Namespace) -> None:
    """Start a proxy and spawn ``codex`` against it."""

    from switchyard.cli.launchers.codex_cli_launcher import (
        launch_codex,
        launch_codex_random_routing,
    )

    if not args.dry_run:
        maybe_bootstrap_launch_config(
            args,
            target="codex",
            api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
        )
    configured_launch = load_user_config().launch_target("codex")
    route = route_from_launch_args(args, configured_launch.effective_route())
    require_route_model(route, target="codex")

    api_key, base_url = resolve_launch_connectivity(
        args,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY"),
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
    api_key_set = bool(primary_connectivity.api_key) and (
        route.type != "random" or bool(weak_connectivity.api_key)
    )
    codex_args = strip_forwarded_args(args.codex_args)

    if args.dry_run:
        if route.type == "random":
            build_random_routing_config(
                route,
                primary=placeholder_launch_tier_key(primary_connectivity),
                weak=placeholder_launch_tier_key(weak_connectivity),
                timeout=args.timeout,
            )
        print(format_dry_run(
            target="codex",
            route=route,
            base_url=primary_connectivity.base_url,
            api_key_set=api_key_set,
            port=args.port,
            timeout=args.timeout,
            forwarded_args=codex_args,
        ))
        return

    intake = resolve_launch_intake_config(
        args, target="codex", default_app="codex-switchyard",
    )

    if route.type == "random":
        primary_connectivity = require_launch_tier_key(
            target="codex",
            tier=PRIMARY_TIER,
            connectivity=primary_connectivity,
        )
        weak_connectivity = require_launch_tier_key(
            target="codex",
            tier=WEAK_TIER,
            connectivity=weak_connectivity,
        )
        config = build_random_routing_config(
            route,
            primary=primary_connectivity,
            weak=weak_connectivity,
            timeout=args.timeout,
        )
        raise SystemExit(launch_codex_random_routing(
            config=config,
            port=args.port,
            codex_args=codex_args,
            intake=intake,
            discovery_disabled=bool(getattr(args, "no_model_discovery", False)),
        ))

    primary_connectivity = require_launch_tier_key(
        target="codex",
        tier=PRIMARY_TIER,
        connectivity=primary_connectivity,
    )
    raise SystemExit(launch_codex(
        model=require_route_model(route, target="codex"),
        base_url=primary_connectivity.base_url,
        api_key=primary_connectivity.api_key or "dummy",
        port=args.port,
        timeout=args.timeout,
        codex_args=codex_args,
        intake=intake,
    ))


__all__ = [
    "cmd_launch_claude",
    "cmd_launch_codex",
    "launch_requirements_satisfied",
    "maybe_bootstrap_launch_config",
    "resolve_launch_connectivity",
    "resolve_launch_intake_config",
    "resolve_route_tier_connectivity",
    "route_from_launch_args",
    "route_from_random_config",
]
