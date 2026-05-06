# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Implementation of ``nemo-switchyard configure``."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from typing import cast

from switchyard.cli.command_utils import (
    REASONING_EFFORT_CHOICES,
    build_launch_config_wizard,
    discover_models,
    is_interactive_terminal,
    parse_probability,
)
from switchyard.cli.config.user_config import (
    DEFAULT_INFERENCE_HUB_BASE_URL,
    PRIMARY_TIER,
    WEAK_TIER,
    LaunchConfig,
    LaunchCredentials,
    LaunchRouteConfig,
    LaunchRouteType,
    LaunchTierEndpointConfig,
    ProviderConfig,
    UserConfig,
    UserCredentials,
    build_redacted_snapshot,
    get_config_path,
    get_credentials_path,
    load_user_config,
    load_user_credentials,
    reset_user_config,
    save_user_config,
    save_user_credentials,
)
from switchyard.cli.model_catalog.model_discovery import (
    choose_default_claude_model,
    choose_default_codex_model,
    claude_model_candidates,
    codex_model_candidates,
)
from switchyard.cli.output import format_config_snapshot
from switchyard.cli.tui.launch_config_wizard import LaunchConfigWizard
from switchyard.lib.backends.llm_backend_tuning import ReasoningEffort

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LaunchEndpointSelection:
    """Configure-time endpoint choice for one launch tier."""

    endpoint: LaunchTierEndpointConfig | None
    api_key: str | None
    effective_base_url: str
    effective_api_key: str


def _endpoint_override(
    base_url: str | None,
    *,
    default_base_url: str,
) -> LaunchTierEndpointConfig | None:
    if not base_url or base_url == default_base_url:
        return None
    return LaunchTierEndpointConfig(base_url=base_url)


def _api_key_override(api_key: str | None, *, default_api_key: str) -> str | None:
    if not api_key or api_key == default_api_key:
        return None
    return api_key


def _select_launch_endpoint(
    *,
    wizard: LaunchConfigWizard | None,
    interactive: bool,
    label: str,
    cli_base_url: str | None,
    cli_api_key: str | None,
    existing_endpoint: LaunchTierEndpointConfig,
    existing_api_key: str | None,
    default_base_url: str,
    default_api_key: str,
) -> _LaunchEndpointSelection:
    """Resolve configure-time endpoint overrides for one launch tier."""

    existing_base_url = existing_endpoint.base_url
    existing_effective_base_url = existing_base_url or default_base_url
    existing_effective_api_key = existing_api_key or default_api_key
    if cli_base_url or cli_api_key:
        effective_base_url = cli_base_url or existing_effective_base_url
        effective_api_key = cli_api_key or existing_effective_api_key
        return _LaunchEndpointSelection(
            endpoint=_endpoint_override(
                effective_base_url,
                default_base_url=default_base_url,
            ),
            api_key=_api_key_override(
                effective_api_key,
                default_api_key=default_api_key,
            ),
            effective_base_url=effective_base_url,
            effective_api_key=effective_api_key,
        )

    has_existing_override = bool(existing_base_url or existing_api_key)
    if interactive and wizard:
        mode = wizard.select_endpoint_mode(
            label,
            default="custom" if has_existing_override else "default",
        )
        if mode == "default":
            return _LaunchEndpointSelection(
                endpoint=None,
                api_key=None,
                effective_base_url=default_base_url,
                effective_api_key=default_api_key,
            )
        effective_base_url = wizard.prompt_endpoint_base_url(
            label,
            existing_effective_base_url,
        )
        effective_api_key = wizard.prompt_endpoint_api_key(
            label,
            existing_effective_api_key,
        )
        return _LaunchEndpointSelection(
            endpoint=_endpoint_override(
                effective_base_url,
                default_base_url=default_base_url,
            ),
            api_key=_api_key_override(
                effective_api_key,
                default_api_key=default_api_key,
            ),
            effective_base_url=effective_base_url,
            effective_api_key=effective_api_key,
        )

    return _LaunchEndpointSelection(
        endpoint=_endpoint_override(
            existing_effective_base_url,
            default_base_url=default_base_url,
        ),
        api_key=_api_key_override(
            existing_effective_api_key,
            default_api_key=default_api_key,
        ),
        effective_base_url=existing_effective_base_url,
        effective_api_key=existing_effective_api_key,
    )


def _route_endpoints(
    *,
    primary: _LaunchEndpointSelection,
    weak: _LaunchEndpointSelection | None,
) -> dict[str, LaunchTierEndpointConfig] | None:
    endpoints: dict[str, LaunchTierEndpointConfig] = {}
    if primary.endpoint:
        endpoints[PRIMARY_TIER] = primary.endpoint
    if weak and weak.endpoint:
        endpoints[WEAK_TIER] = weak.endpoint
    return endpoints or None


def _launch_credentials(
    *,
    primary: _LaunchEndpointSelection,
    weak: _LaunchEndpointSelection | None,
) -> LaunchCredentials:
    api_keys: dict[str, str] = {}
    if primary.api_key:
        api_keys[PRIMARY_TIER] = primary.api_key
    if weak and weak.api_key:
        api_keys[WEAK_TIER] = weak.api_key
    return LaunchCredentials(api_keys=api_keys or None)


def _discover_models_for_endpoint(
    *,
    cache: dict[tuple[str, str], list[str]],
    base_url: str,
    api_key: str,
    disabled: bool,
) -> list[str]:
    key = (base_url, api_key)
    if key not in cache:
        cache[key] = discover_models(base_url, api_key, disabled=disabled)
    return cache[key]


def _default_weak_model(
    *, primary_model: str | None, preferred: list[str], all_models: list[str],
) -> str | None:
    for model_id in [*preferred, *all_models]:
        if model_id and model_id != primary_model:
            return model_id
    return None


def _route_type(value: str) -> LaunchRouteType:
    if value not in ("single", "random"):
        raise SystemExit("routing mode must be one of: single, random.")
    return cast(LaunchRouteType, value)


def cmd_configure(args: argparse.Namespace) -> None:
    """Set, show, or reset user-level launcher defaults."""

    if args.show:
        snapshot = build_redacted_snapshot()
        if bool(getattr(args, "json", False)):
            print(json.dumps(snapshot, indent=2, sort_keys=True))
        else:
            print(format_config_snapshot(snapshot))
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
    existing_claude_credentials = existing_credentials.launch_target("claude")
    existing_codex_credentials = existing_credentials.launch_target("codex")
    reuse_existing_provider = bool(getattr(args, "reuse_existing_provider", False))
    interactive = is_interactive_terminal()
    wizard = build_launch_config_wizard(args) if interactive else None
    if wizard:
        wizard.start(target=target_scope)

    base_url_default = existing_provider.base_url or DEFAULT_INFERENCE_HUB_BASE_URL
    if args.base_url:
        base_url = args.base_url
    elif reuse_existing_provider and existing_provider.base_url:
        base_url = existing_provider.base_url
    elif interactive and wizard:
        base_url = wizard.prompt_default_base_url(base_url_default)
    else:
        base_url = base_url_default

    api_key = args.api_key
    if not api_key:
        existing_api_key = existing_credentials.api_key(provider)
        prompt_default_api_key = (
            existing_api_key
            or getattr(args, "prompt_default_api_key", None)
        )
        prompt_default_api_key_source = getattr(
            args, "prompt_default_api_key_source", None,
        )
        if reuse_existing_provider and existing_api_key:
            api_key = existing_api_key
        elif interactive and wizard:
            api_key = wizard.prompt_default_api_key(
                prompt_default_api_key,
                default_source=prompt_default_api_key_source,
            )
        else:
            api_key = prompt_default_api_key
    if not api_key:
        raise SystemExit(
            "configure requires an API key. Pass --api-key or run in an "
            "interactive terminal."
        )

    model_catalog_cache: dict[tuple[str, str], list[str]] = {}

    def _models_for(selection: _LaunchEndpointSelection) -> list[str]:
        return _discover_models_for_endpoint(
            cache=model_catalog_cache,
            base_url=selection.effective_base_url,
            api_key=selection.effective_api_key,
            disabled=args.no_model_discovery,
        )

    existing_claude_route = existing_claude.effective_route()
    claude_model = existing_claude_route.model
    claude_reasoning_effort = (
        existing_claude_route.reasoning_effort
        or existing_claude.reasoning_effort
        or ReasoningEffort.HIGH.value
    )
    claude_routing: LaunchRouteType = existing_claude_route.type
    claude_weak_model = existing_claude_route.weak_model
    claude_strong_probability = existing_claude_route.strong_probability
    claude_primary_endpoint: _LaunchEndpointSelection | None = None
    claude_weak_endpoint: _LaunchEndpointSelection | None = None
    if configure_claude:
        claude_primary_endpoint = _select_launch_endpoint(
            wizard=wizard,
            interactive=interactive,
            label="Claude Code",
            cli_base_url=args.claude_base_url,
            cli_api_key=args.claude_api_key,
            existing_endpoint=existing_claude_route.endpoint(PRIMARY_TIER),
            existing_api_key=existing_claude_credentials.api_key(PRIMARY_TIER),
            default_base_url=base_url,
            default_api_key=api_key,
        )
        claude_model_ids = _models_for(claude_primary_endpoint)
        discovered_claude = choose_default_claude_model(claude_model_ids)
        claude_default = args.claude_model or existing_claude_route.model or discovered_claude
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
                preferred_model_ids=claude_model_candidates(claude_model_ids),
                all_model_ids=claude_model_ids,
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
                choices=REASONING_EFFORT_CHOICES,
            )
        else:
            claude_reasoning_effort = reasoning_default

        routing_default = (
            _route_type(args.claude_routing)
            if args.claude_routing else existing_claude_route.type
        )
        if args.claude_routing:
            claude_routing = _route_type(args.claude_routing)
        elif interactive and wizard:
            claude_routing = _route_type(
                wizard.select_routing_mode(default=routing_default),
            )
        else:
            claude_routing = routing_default

        if claude_routing == "random":
            claude_weak_endpoint = _select_launch_endpoint(
                wizard=wizard,
                interactive=interactive,
                label="Weaker model",
                cli_base_url=args.claude_weak_base_url,
                cli_api_key=args.claude_weak_api_key,
                existing_endpoint=existing_claude_route.endpoint(WEAK_TIER),
                existing_api_key=existing_claude_credentials.api_key(WEAK_TIER),
                default_base_url=base_url,
                default_api_key=api_key,
            )
            claude_weak_model_ids = _models_for(claude_weak_endpoint)
            weak_default = (
                args.claude_weak_model
                or existing_claude_route.weak_model
                or _default_weak_model(
                    primary_model=claude_model,
                    preferred=codex_model_candidates(claude_weak_model_ids),
                    all_models=claude_weak_model_ids,
                )
            )
            if not weak_default and not interactive:
                raise SystemExit(
                    "Claude random routing requires --claude-weak-model "
                    "or an interactive terminal."
                )
            if args.claude_weak_model:
                claude_weak_model = args.claude_weak_model
            elif interactive and wizard:
                claude_weak_model = wizard.select_model(
                    "Weaker",
                    preferred_model_ids=codex_model_candidates(claude_weak_model_ids),
                    all_model_ids=claude_weak_model_ids,
                    default=weak_default,
                )
            else:
                claude_weak_model = weak_default

            probability_default = (
                args.claude_strong_probability
                if args.claude_strong_probability is not None
                else existing_claude_route.strong_probability
            )
            if args.claude_strong_probability is not None:
                claude_strong_probability = parse_probability(
                    args.claude_strong_probability,
                )
            elif interactive and wizard:
                claude_strong_probability = wizard.prompt_strong_probability(
                    probability_default,
                )
            else:
                claude_strong_probability = probability_default
        else:
            claude_weak_model = None
            claude_strong_probability = 0.5
            claude_weak_endpoint = None

    existing_codex_route = existing_codex.effective_route()
    codex_model = existing_codex_route.model
    codex_routing: LaunchRouteType = existing_codex_route.type
    codex_weak_model = existing_codex_route.weak_model
    codex_strong_probability = existing_codex_route.strong_probability
    codex_primary_endpoint: _LaunchEndpointSelection | None = None
    codex_weak_endpoint: _LaunchEndpointSelection | None = None
    if configure_codex:
        codex_primary_endpoint = _select_launch_endpoint(
            wizard=wizard,
            interactive=interactive,
            label="Codex",
            cli_base_url=args.codex_base_url,
            cli_api_key=args.codex_api_key,
            existing_endpoint=existing_codex_route.endpoint(PRIMARY_TIER),
            existing_api_key=existing_codex_credentials.api_key(PRIMARY_TIER),
            default_base_url=base_url,
            default_api_key=api_key,
        )
        codex_model_ids = _models_for(codex_primary_endpoint)
        discovered_codex = choose_default_codex_model(codex_model_ids)
        codex_default = args.codex_model or existing_codex_route.model or discovered_codex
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
                preferred_model_ids=codex_model_candidates(codex_model_ids),
                all_model_ids=codex_model_ids,
                default=codex_default,
            )
        else:
            codex_model = codex_default

        routing_default = (
            _route_type(args.codex_routing)
            if args.codex_routing else existing_codex_route.type
        )
        if args.codex_routing:
            codex_routing = _route_type(args.codex_routing)
        elif interactive and wizard:
            codex_routing = _route_type(
                wizard.select_routing_mode(default=routing_default),
            )
        else:
            codex_routing = routing_default

        if codex_routing == "random":
            codex_weak_endpoint = _select_launch_endpoint(
                wizard=wizard,
                interactive=interactive,
                label="Weaker model",
                cli_base_url=args.codex_weak_base_url,
                cli_api_key=args.codex_weak_api_key,
                existing_endpoint=existing_codex_route.endpoint(WEAK_TIER),
                existing_api_key=existing_codex_credentials.api_key(WEAK_TIER),
                default_base_url=base_url,
                default_api_key=api_key,
            )
            codex_weak_model_ids = _models_for(codex_weak_endpoint)
            weak_default = (
                args.codex_weak_model
                or existing_codex_route.weak_model
                or _default_weak_model(
                    primary_model=codex_model,
                    preferred=codex_model_candidates(codex_weak_model_ids),
                    all_models=codex_weak_model_ids,
                )
            )
            if not weak_default and not interactive:
                raise SystemExit(
                    "Codex random routing requires --codex-weak-model "
                    "or an interactive terminal."
                )
            if args.codex_weak_model:
                codex_weak_model = args.codex_weak_model
            elif interactive and wizard:
                codex_weak_model = wizard.select_model(
                    "Weaker",
                    preferred_model_ids=codex_model_candidates(codex_weak_model_ids),
                    all_model_ids=codex_weak_model_ids,
                    default=weak_default,
                )
            else:
                codex_weak_model = weak_default

            probability_default = (
                args.codex_strong_probability
                if args.codex_strong_probability is not None
                else existing_codex_route.strong_probability
            )
            if args.codex_strong_probability is not None:
                codex_strong_probability = parse_probability(
                    args.codex_strong_probability,
                )
            elif interactive and wizard:
                codex_strong_probability = wizard.prompt_strong_probability(
                    probability_default,
                )
            else:
                codex_strong_probability = probability_default
        else:
            codex_weak_model = None
            codex_strong_probability = 0.5
            codex_weak_endpoint = None

    providers = dict(existing_config.providers or {})
    providers[provider] = ProviderConfig(base_url=base_url)
    launch = dict(existing_config.launch or {})
    if configure_claude:
        if claude_primary_endpoint is None:
            raise AssertionError("Claude endpoint selection was not resolved")
        launch["claude"] = LaunchConfig(
            model=claude_model,
            reasoning_effort=claude_reasoning_effort,
            route=LaunchRouteConfig(
                type=claude_routing,
                model=claude_model,
                weak_model=claude_weak_model,
                strong_probability=claude_strong_probability,
                reasoning_effort=claude_reasoning_effort,
                endpoints=_route_endpoints(
                    primary=claude_primary_endpoint,
                    weak=claude_weak_endpoint,
                ),
            ),
        )
    if configure_codex:
        if codex_primary_endpoint is None:
            raise AssertionError("Codex endpoint selection was not resolved")
        launch["codex"] = LaunchConfig(
            model=codex_model,
            route=LaunchRouteConfig(
                type=codex_routing,
                model=codex_model,
                weak_model=codex_weak_model,
                strong_probability=codex_strong_probability,
                endpoints=_route_endpoints(
                    primary=codex_primary_endpoint,
                    weak=codex_weak_endpoint,
                ),
            ),
        )
    save_user_config(
        UserConfig(
            default_provider=provider,
            providers=providers,
            launch=launch,
        ),
    )

    api_keys = dict(existing_credentials.api_keys or {})
    api_keys[provider] = api_key
    launch_credentials = dict(existing_credentials.launch or {})
    if configure_claude:
        if claude_primary_endpoint is None:
            raise AssertionError("Claude endpoint selection was not resolved")
        launch_credentials["claude"] = _launch_credentials(
            primary=claude_primary_endpoint,
            weak=claude_weak_endpoint,
        )
    if configure_codex:
        if codex_primary_endpoint is None:
            raise AssertionError("Codex endpoint selection was not resolved")
        launch_credentials["codex"] = _launch_credentials(
            primary=codex_primary_endpoint,
            weak=codex_weak_endpoint,
        )
    save_user_credentials(
        UserCredentials(api_keys=api_keys, launch=launch_credentials),
    )

    print(f"Saved Switchyard config to {get_config_path()}")
    print(f"Saved Switchyard credentials to {get_credentials_path()}")


__all__ = ["cmd_configure"]
