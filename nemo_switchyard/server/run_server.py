#!/usr/bin/env python3
"""Unified CLI entry point for NemoSwitchyard server.

Subcommands:
    passthrough   Direct proxy to a single LLM backend (OpenAI SDK).
    routellm      RouteLLM routing between strong/weak models.
    opencode      Passthrough with always-on trace collection.
    vllm-router   vLLM Semantic Router plugin-based routing.

Examples:
    nemo-switchyard passthrough --port 4000
    nemo-switchyard passthrough --inbound anthropic --port 4000
    nemo-switchyard routellm --strong-model gpt-4o --weak-model gpt-4o-mini
    nemo-switchyard opencode --port 4000
    nemo-switchyard vllm-router --classification-url http://localhost:8080/api/v1/classify/intent
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nemo_switchyard.server.endpoint_sets import InboundFormat, build_endpoints
from nemo_switchyard.server.server import NemoSwitchyardServer
from nemo_switchyard.server.server_config import (
    NemoSwitchyardServerConfig,
    resolve_port,
)

if TYPE_CHECKING:
    from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint
    from nemo_switchyard.strategy.base import NemoSwitchyardStrategy

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).parent.parent.parent
_DEFAULT_SECRETS_FILE = _REPO_ROOT / "secrets" / "secrets.json"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _load_secrets(secrets_file: Path | None = None) -> dict[str, Any]:
    """Load secrets from secrets.json, returning an empty dict if not found."""
    path = secrets_file or _DEFAULT_SECRETS_FILE
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Register arguments shared by every subcommand."""
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    parser.add_argument(
        "--inbound",
        type=str,
        default=None,  # each subcommand sets its own default
        choices=[f.value for f in InboundFormat],
        help="Inbound API format: openai, anthropic, or both",
    )
    parser.add_argument(
        "--api-key", type=str, default=None,
        help="API key for the backend LLM (falls back to env vars / secrets.json)",
    )
    parser.add_argument(
        "--base-url", type=str, default=None,
        help="Base URL for the backend LLM API",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model name override (replaces model from incoming requests)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument(
        "--workers", "-w", type=int,
        default=int(os.environ.get("SWITCHYARD_WORKERS", "1")),
        help="Number of uvicorn worker processes (default: 1, or SWITCHYARD_WORKERS env var)",
    )


def _add_rl_logging_args(parser: argparse.ArgumentParser) -> None:
    """Register RL / trace logging arguments."""
    parser.add_argument(
        "--enable-rl-logging", action="store_true",
        help="Enable RL data logging for training data collection",
    )
    parser.add_argument(
        "--rl-log-dir", type=str, default="./rl_data",
        help="Directory for RL data logs (default: ./rl_data)",
    )
    parser.add_argument(
        "--processor-type", type=str, default="pair",
        choices=["message_history", "pair"],
        help="Log processor type (default: pair)",
    )
    parser.add_argument(
        "--provider-id", type=str, default="openai",
        help="Provider ID for pair processor (default: openai)",
    )
    parser.add_argument(
        "--agent", type=str, default="assistant",
        help="Agent name for pair processor (default: assistant)",
    )


def _resolve_credentials_from_env(
    args: argparse.Namespace,
    *,
    check_anthropic: bool = False,
) -> tuple[str | None, str | None]:
    """Return (api_key, base_url) resolved from args + env vars."""
    if check_anthropic:
        api_key = (
            args.api_key
            or os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
    else:
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    base_url = (
        args.base_url
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
    )
    return api_key, base_url


def _build_and_serve(
    args: argparse.Namespace,
    strategies: list[NemoSwitchyardStrategy],
    *,
    inbound_default: str = "openai",
    disable_backend_streaming: bool = False,
    extra_endpoints: list[NemoSwitchyardEndpoint] | None = None,
) -> None:
    """Wire everything together and start the server."""
    from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard

    inbound = InboundFormat(args.inbound or inbound_default)
    endpoints = build_endpoints(
        inbound,
        disable_backend_streaming=disable_backend_streaming,
    )
    if extra_endpoints:
        endpoints.extend(extra_endpoints)

    port = args.port or resolve_port()
    workers = getattr(args, "workers", 1)
    switchyard = NemoSwitchyard(strategies)
    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=endpoints,
        config=NemoSwitchyardServerConfig(host=args.host, port=port, workers=workers),
    )
    server.serve(reload=args.reload)


# ---------------------------------------------------------------------------
# Subcommand: passthrough
# ---------------------------------------------------------------------------

def _cmd_passthrough(args: argparse.Namespace) -> None:
    """Direct proxy to a single LLM backend via the OpenAI SDK."""
    from nemo_switchyard.config.openai_client import (
        NemoSwitchyardOpenAIClientStrategyConfig,
    )
    from nemo_switchyard.config.streaming_data_logging import (
        NemoSwitchyardStreamingDataLoggingStrategyConfig,
    )
    from nemo_switchyard.strategy import (
        NemoSwitchyardOpenAIClientStrategy,
        NemoSwitchyardRequestBufferStrategy,
        NemoSwitchyardStreamingDataLoggingStrategy,
    )

    inbound = InboundFormat(args.inbound or "openai")
    check_anthropic = inbound in (InboundFormat.ANTHROPIC, InboundFormat.BOTH)
    api_key, base_url = _resolve_credentials_from_env(
        args, check_anthropic=check_anthropic,
    )

    if not api_key:
        logger.warning("No API key provided. Set --api-key or an appropriate env var.")

    openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key, base_url=base_url, model=args.model,
    )

    strategies: list[NemoSwitchyardStrategy] = []
    if args.enable_rl_logging:
        strategies.append(NemoSwitchyardRequestBufferStrategy())

    strategies.append(NemoSwitchyardOpenAIClientStrategy(openai_config))

    if args.enable_rl_logging:
        streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=args.rl_log_dir,
            processor_type=args.processor_type,
            provider_id=args.provider_id,
            agent=args.agent,
        )
        strategies.append(NemoSwitchyardStreamingDataLoggingStrategy(streaming_config))

    _build_and_serve(
        args, strategies,
        inbound_default="openai",
        disable_backend_streaming=getattr(args, "disable_backend_streaming", False),
    )


# ---------------------------------------------------------------------------
# Subcommand: opencode
# ---------------------------------------------------------------------------

def _cmd_opencode(args: argparse.Namespace) -> None:
    """Passthrough with always-on trace collection for OpenCode."""
    from nemo_switchyard.config.debug import (
        NemoSwitchyardDebugStrategyConfig,
    )
    from nemo_switchyard.config.openai_client import (
        NemoSwitchyardOpenAIClientStrategyConfig,
    )
    from nemo_switchyard.config.streaming_data_logging import (
        NemoSwitchyardStreamingDataLoggingStrategyConfig,
    )
    from nemo_switchyard.strategy import (
        NemoSwitchyardDebugStrategy,
        NemoSwitchyardOpenAIClientStrategy,
        NemoSwitchyardRequestBufferStrategy,
        NemoSwitchyardStreamingDataLoggingStrategy,
    )

    api_key, base_url = _resolve_credentials_from_env(args)

    openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key, base_url=base_url, model=args.model,
    )
    streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
        log_dir=args.rl_log_dir,
        processor_type=args.processor_type,
        provider_id=args.provider_id,
        agent=args.agent,
    )
    truncate_limit = None if args.debug_truncate == 0 else args.debug_truncate
    debug_config = NemoSwitchyardDebugStrategyConfig(
        enabled=args.debug, truncate_content=truncate_limit,
    )

    strategies: list[NemoSwitchyardStrategy] = [
        NemoSwitchyardDebugStrategy(debug_config),
        NemoSwitchyardRequestBufferStrategy(),
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardStreamingDataLoggingStrategy(streaming_config),
        NemoSwitchyardDebugStrategy(debug_config),
    ]

    logger.info("OpenCode proxy starting with session-based logging to: %s", args.rl_log_dir)
    if args.debug:
        logger.info("Debug mode enabled")

    _build_and_serve(args, strategies, inbound_default="openai")


# ---------------------------------------------------------------------------
# Subcommand: routellm
# ---------------------------------------------------------------------------

_UNSET = object()


def _cmd_routellm(args: argparse.Namespace) -> None:
    """RouteLLM routing between strong/weak models."""
    from nemo_switchyard.config.routellm import (
        ModelBackendConfig,
        ModelConfig,
        NemoSwitchyardRouteLLMStrategyConfig,
        ReasoningEffortPolicy,
        RouteLLMConfigPreset,
    )
    # Resolve credentials: CLI > env > secrets.json
    secrets = _load_secrets()
    secrets_api_key = None
    secrets_base_url = None
    secrets_port = None
    if secrets:
        first_provider = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            secrets_api_key = first_provider.get("api_key")
            secrets_base_url = first_provider.get("base_url")
        server_section = secrets.get("server", {})
        if isinstance(server_section, dict) and "port" in server_section:
            secrets_port = int(server_section["port"])

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or secrets_api_key
    api_base = args.api_base or secrets_base_url
    if args.port is None and secrets_port is not None:
        args.port = secrets_port

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key, add secrets/secrets.json, "
            "or set OPENAI_API_KEY environment variable."
        )

    if api_key and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key

    # Build strategy config from preset + CLI overrides
    cli_overrides: dict[str, Any] = {}
    _CLI_TO_CONFIG = {
        "strong_model": "strong_model",
        "weak_model": "weak_model",
        "router_type": "router_type",
        "threshold": "threshold",
        "max_routing_tokens": "max_routing_tokens",
        "router_checkpoint": "router_checkpoint",
        "no_cache_for_benchmark": "no_cache_for_benchmark",
        "max_context_tokens": "max_context_tokens",
    }
    for arg_name, config_name in _CLI_TO_CONFIG.items():
        val = getattr(args, arg_name, _UNSET)
        if val is not _UNSET:
            cli_overrides[config_name] = val

    _strong_cfg_overrides: dict[str, Any] = {}
    _weak_cfg_overrides: dict[str, Any] = {}
    if getattr(args, "strong_reasoning_policy", _UNSET) is not _UNSET:
        _strong_cfg_overrides["reasoning_effort_policy"] = ReasoningEffortPolicy(
            args.strong_reasoning_policy
        )
    if getattr(args, "strong_max_output_tokens", _UNSET) is not _UNSET:
        _strong_cfg_overrides["max_output_tokens"] = args.strong_max_output_tokens
    if getattr(args, "weak_reasoning_policy", _UNSET) is not _UNSET:
        _weak_cfg_overrides["reasoning_effort_policy"] = ReasoningEffortPolicy(
            args.weak_reasoning_policy
        )
    if getattr(args, "weak_max_output_tokens", _UNSET) is not _UNSET:
        _weak_cfg_overrides["max_output_tokens"] = args.weak_max_output_tokens

    if args.strong_api_base:
        _strong_cfg_overrides["backend"] = ModelBackendConfig(
            api_base=args.strong_api_base,
            api_key=args.strong_api_key,
            api_format=args.strong_api_format,
            model_name=args.strong_model_name,
        )
    if args.weak_api_base:
        _weak_cfg_overrides["backend"] = ModelBackendConfig(
            api_base=args.weak_api_base,
            api_key=args.weak_api_key,
            api_format=args.weak_api_format,
            model_name=args.weak_model_name,
        )

    if _strong_cfg_overrides:
        cli_overrides["strong_model_config"] = ModelConfig(**_strong_cfg_overrides)
    if _weak_cfg_overrides:
        cli_overrides["weak_model_config"] = ModelConfig(**_weak_cfg_overrides)

    if args.router_config:
        preset = RouteLLMConfigPreset(args.router_config)
        strategy_cfg = NemoSwitchyardRouteLLMStrategyConfig.from_preset(
            preset, **cli_overrides,
        )
        logger.info(
            "Using preset '%s' with %d CLI override(s)",
            args.router_config, len(cli_overrides),
        )
    else:
        strategy_cfg = NemoSwitchyardRouteLLMStrategyConfig(**cli_overrides)

    strategy_cfg.api_key = api_key
    strategy_cfg.api_base = api_base

    if strategy_cfg.max_context_tokens == 0:
        env_mct = int(os.environ.get("MAX_CONTEXT_TOKENS", "0"))
        if env_mct:
            strategy_cfg.max_context_tokens = env_mct

    # Monkey-patch RouteLLM embedding client for mf/sw_ranking routers
    embedding_routers = {"mf", "sw_ranking"}
    if strategy_cfg.router_type in embedding_routers:
        import routellm.routers.matrix_factorization.model as mf_model
        import routellm.routers.similarity_weighted.utils as sw_utils
        from openai import OpenAI

        embeddings_api_base = args.embeddings_api_base or os.environ.get(
            "EMBEDDINGS_API_BASE", os.environ.get("OPENAI_API_BASE"),
        )
        embeddings_api_key = args.embeddings_api_key or os.environ.get(
            "EMBEDDINGS_API_KEY", os.environ.get("OPENAI_API_KEY"),
        )
        client_kwargs: dict[str, Any] = {"api_key": embeddings_api_key}
        if embeddings_api_base:
            client_kwargs["base_url"] = embeddings_api_base
        patched_client = OpenAI(**client_kwargs)
        sw_utils.OPENAI_CLIENT = patched_client
        mf_model.OPENAI_CLIENT = patched_client
        logger.info(
            "Patched RouteLLM embedding client -> %s",
            embeddings_api_base or "api.openai.com",
        )

    if args.routellm_config:
        import yaml

        with open(args.routellm_config) as f:
            strategy_cfg.routellm_config = yaml.safe_load(f)
        logger.info("Loaded custom RouteLLM config from %s", args.routellm_config)

    # Build strategy chain
    from nemo_switchyard.strategy.routellm import (
        NemoSwitchyardRouteLLMStrategy,
    )

    routellm_strategy = NemoSwitchyardRouteLLMStrategy(strategy_cfg)
    strategies: list[NemoSwitchyardStrategy] = []

    if args.enable_trace_logging:
        from nemo_switchyard.config.streaming_data_logging import (
            NemoSwitchyardStreamingDataLoggingStrategyConfig,
        )
        from nemo_switchyard.strategy.request_buffer import (
            NemoSwitchyardRequestBufferStrategy,
        )
        from nemo_switchyard.strategy.streaming_data_logging import (
            NemoSwitchyardStreamingDataLoggingStrategy,
        )

        trace_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=args.trace_log_dir,
            processor_type=args.trace_processor_type,
            provider_id="routellm",
            agent="routellm-router",
        )
        strategies.append(NemoSwitchyardRequestBufferStrategy())
        strategies.append(routellm_strategy)
        strategies.append(NemoSwitchyardStreamingDataLoggingStrategy(trace_config))
        logger.info(
            "Trace logging enabled: dir=%s, format=%s",
            args.trace_log_dir, args.trace_processor_type,
        )
    else:
        strategies.append(routellm_strategy)

    # Patch embedding model name after router construction
    embeddings_model = getattr(args, "embeddings_model", None) or os.environ.get(
        "EMBEDDINGS_MODEL",
    )
    if embeddings_model and strategy_cfg.router_type in embedding_routers:
        router_obj = routellm_strategy.controller.routers[strategy_cfg.router_type]
        if hasattr(router_obj, "model") and hasattr(router_obj.model, "embedding_model"):
            router_obj.model.embedding_model = embeddings_model
            logger.info("Patched embedding model -> %s", embeddings_model)

    logger.info(
        "Router config: type=%s, threshold=%s, strong=%s, weak=%s",
        strategy_cfg.router_type, strategy_cfg.threshold,
        strategy_cfg.strong_model, strategy_cfg.weak_model,
    )

    _build_and_serve(
        args, strategies,
        inbound_default="openai",
    )


# ---------------------------------------------------------------------------
# Subcommand: orchestrator
# ---------------------------------------------------------------------------

def _cmd_orchestrator(args: argparse.Namespace) -> None:
    """Central orchestrator with specialist LLMs as agent-tools."""
    from nemo_switchyard.config.orchestrator.agents_sdk import (
        ModelDescriptor,
    )
    from nemo_switchyard.config.orchestrator.recipes import (
        OrchestratorRecipeFactory,
    )
    from nemo_switchyard.config.routellm import (
        ModelBackendConfig,
        ModelConfig,
        ReasoningEffortPolicy,
    )
    from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

    secrets = _load_secrets()
    secrets_api_key = None
    secrets_base_url = None
    secrets_port = None
    if secrets:
        nvidia_secrets = secrets.get("nvidia", {})
        if isinstance(nvidia_secrets, dict):
            secrets_api_key = nvidia_secrets.get("api_key")
            secrets_base_url = nvidia_secrets.get("base_url")
        if not secrets_api_key:
            first_provider = next(iter(secrets.values()), {})
            if isinstance(first_provider, dict):
                secrets_api_key = secrets_api_key or first_provider.get("api_key")
                secrets_base_url = secrets_base_url or first_provider.get("base_url")
        server_section = secrets.get("server", {})
        if isinstance(server_section, dict) and "port" in server_section:
            secrets_port = int(server_section["port"])

    api_key = (
        args.api_key
        or os.environ.get("NVIDIA_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or secrets_api_key
    )
    api_base = (
        args.api_base
        or os.environ.get("NVIDIA_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or secrets_base_url
    )
    if args.port is None and secrets_port is not None:
        args.port = secrets_port

    if api_key and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key

    engine = getattr(args, "engine", "agents-sdk")
    preset = getattr(args, "preset", None)

    # ----- LangGraph engine -----
    if engine == "langgraph":
        switchyard = NemoSwitchyardRecipes.orchestrator_langgraph_recipe(
            preset=preset,
            executor_model=args.orchestrator_model,
            api_key=api_key,
            base_url=api_base,
            max_iterations=getattr(args, "max_iterations", 25),
        )
        logger.info(
            "LangGraph orchestrator: model=%s, preset=%s, max_iterations=%d",
            args.orchestrator_model,
            preset or "(none)",
            getattr(args, "max_iterations", 25),
        )
        _build_and_serve(args, switchyard.strategies, inbound_default="openai")
        return

    # ----- Agents SDK engine (default) -----
    if preset:
        switchyard = NemoSwitchyardRecipes.orchestrator_recipe(
            preset=preset,
            orchestrator_model=args.orchestrator_model,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=args.max_delegation_depth,
        )
        factory_method = OrchestratorRecipeFactory.get(preset)
        default_config = factory_method(api_key=api_key, api_base=api_base)
        specialist_names = [s.tool_name or s.model_id for s in default_config.available_models]
        logger.info(
            "Orchestrator config: preset=%s, model=%s, specialists=%s, depth=%d",
            preset,
            args.orchestrator_model,
            specialist_names,
            args.max_delegation_depth,
        )
    else:
        specialists: list[ModelDescriptor] = []
        if args.strong_model:
            policy = ReasoningEffortPolicy(args.strong_reasoning_policy)
            specialists.append(ModelDescriptor(
                model_id=args.strong_model,
                description=args.strong_description,
                config=ModelConfig(
                    reasoning_effort_policy=policy,
                    max_output_tokens=args.strong_max_output_tokens,
                    backend=ModelBackendConfig(
                        api_base=api_base,
                        api_key=api_key,
                    ) if api_base else None,
                ),
            ))
        if args.weak_model:
            policy = ReasoningEffortPolicy(args.weak_reasoning_policy)
            specialists.append(ModelDescriptor(
                model_id=args.weak_model,
                description=args.weak_description,
                config=ModelConfig(
                    reasoning_effort_policy=policy,
                    max_output_tokens=args.weak_max_output_tokens,
                    backend=ModelBackendConfig(
                        api_base=api_base,
                        api_key=api_key,
                    ) if api_base else None,
                ),
            ))

        switchyard = NemoSwitchyardRecipes.orchestrator_recipe(
            orchestrator_model=args.orchestrator_model,
            available_models=specialists or None,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=args.max_delegation_depth,
        )

        logger.info(
            "Orchestrator config: model=%s, specialists=%s, depth=%d",
            args.orchestrator_model,
            [s.model_id for s in specialists] or "(none)",
            args.max_delegation_depth,
        )

    _build_and_serve(args, switchyard.strategies, inbound_default="openai")


# ---------------------------------------------------------------------------
# Subcommand: vllm-router
# ---------------------------------------------------------------------------

def _cmd_vllm_router(args: argparse.Namespace) -> None:
    """vLLM Semantic Router plugin-based routing."""
    from nemo_switchyard.core.recipes import NemoSwitchyardRecipes
    from nemo_switchyard.server.endpoints import RoutingStatsEndpoint

    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)

    secrets = _load_secrets()
    secrets_api_key = None
    secrets_base_url = None
    secrets_port = None
    if secrets:
        first_provider = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            secrets_api_key = first_provider.get("api_key")
            secrets_base_url = first_provider.get("base_url")
        server_section = secrets.get("server", {})
        if isinstance(server_section, dict) and "port" in server_section:
            secrets_port = int(server_section["port"])

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or secrets_api_key
    api_base = args.api_base or secrets_base_url
    if args.port is None and secrets_port is not None:
        args.port = secrets_port

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key, add secrets/secrets.json, "
            "or set OPENAI_API_KEY environment variable."
        )

    model_mapping: dict[str, str] = {}
    if args.model_mapping:
        model_mapping = json.loads(args.model_mapping)

    max_context_tokens = args.max_context_tokens or int(
        os.environ.get("MAX_CONTEXT_TOKENS", "0"),
    )

    switchyard = NemoSwitchyardRecipes.vllm_semantic_router_recipe(
        classification_url=args.classification_url,
        default_model=args.default_model,
        api_base=api_base,
        api_key=api_key,
        model_mapping=model_mapping,
        timeout=args.classification_timeout,
        max_context_tokens=max_context_tokens,
        default_max_tokens=args.max_output_tokens,
        max_classification_chars=args.max_classification_chars,
        confidence_threshold=args.confidence_threshold,
        strong_model=args.strong_model,
    )

    inbound = InboundFormat(args.inbound or "openai")
    endpoints = build_endpoints(inbound)

    strategy = switchyard.strategies[0]
    extra_endpoints = []
    if hasattr(strategy, "get_routing_stats") and hasattr(strategy, "reset_routing_stats"):
        extra_endpoints.append(RoutingStatsEndpoint(strategy))

    port = args.port or 4000

    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=endpoints + extra_endpoints,
        config=NemoSwitchyardServerConfig(host=args.host, port=port),
    )

    logger.info("Starting vLLM-SR server on %s:%d", args.host, port)
    logger.info(
        "Classification URL: %s | Default model: %s",
        args.classification_url, args.default_model,
    )

    server.serve(reload=args.reload)


# ---------------------------------------------------------------------------
# Subcommand: recipe claude-code
# ---------------------------------------------------------------------------

def _cmd_recipe_claude_code(args: argparse.Namespace) -> None:
    """Claude Code routing recipe: random 50/50 routing with Anthropic inbound."""
    from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

    # Resolve credentials: CLI > NVIDIA_API_KEY > OPENAI_API_KEY > secrets.json
    secrets = _load_secrets()
    secrets_api_key = None
    secrets_base_url = None
    secrets_port = None
    if secrets:
        nvidia_secrets = secrets.get("nvidia", {})
        if isinstance(nvidia_secrets, dict):
            secrets_api_key = nvidia_secrets.get("api_key")
            secrets_base_url = nvidia_secrets.get("base_url")
        if not secrets_api_key:
            first_provider = next(iter(secrets.values()), {})
            if isinstance(first_provider, dict):
                secrets_api_key = secrets_api_key or first_provider.get("api_key")
                secrets_base_url = secrets_base_url or first_provider.get("base_url")
        server_section = secrets.get("server", {})
        if isinstance(server_section, dict) and "port" in server_section:
            secrets_port = int(server_section["port"])

    api_key = (
        args.api_key
        or os.environ.get("NVIDIA_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or secrets_api_key
    )
    api_base = (
        args.api_base
        or os.environ.get("NVIDIA_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or secrets_base_url
    )
    if args.port is None and secrets_port is not None:
        args.port = secrets_port

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key, NVIDIA_API_KEY, or OPENAI_API_KEY."
        )

    # RouteLLM Controller needs OPENAI_API_KEY in the environment
    if api_key and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key

    recipe_kwargs: dict = {
        "strong_model": args.strong_model,
        "weak_model": args.weak_model,
        "router_type": args.router_type,
        "threshold": args.threshold,
    }
    if api_key is not None:
        recipe_kwargs["api_key"] = api_key
    if api_base is not None:
        recipe_kwargs["api_base"] = api_base

    switchyard = NemoSwitchyardRecipes.claude_code_recipe(**recipe_kwargs)

    strategies = list(switchyard.strategies)
    if args.enable_trace_logging:
        from nemo_switchyard.config.streaming_data_logging import (
            NemoSwitchyardStreamingDataLoggingStrategyConfig,
        )
        from nemo_switchyard.strategy.request_buffer import (
            NemoSwitchyardRequestBufferStrategy,
        )
        from nemo_switchyard.strategy.streaming_data_logging import (
            NemoSwitchyardStreamingDataLoggingStrategy,
        )

        trace_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=args.trace_log_dir,
            processor_type=args.trace_processor_type,
            provider_id="claude-code",
            agent="claude-code-router",
        )
        strategies.insert(0, NemoSwitchyardRequestBufferStrategy())
        strategies.append(NemoSwitchyardStreamingDataLoggingStrategy(trace_config))
        logger.info(
            "Trace logging enabled: dir=%s, format=%s",
            args.trace_log_dir, args.trace_processor_type,
        )

    logger.info(
        "Claude Code recipe: router=random, threshold=%s, strong=%s, weak=%s",
        args.threshold, args.strong_model, args.weak_model,
    )

    _build_and_serve(
        args, strategies,
        inbound_default="anthropic",
    )


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nemo-switchyard",
        description="NemoSwitchyard — unified LLM proxy server CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Server mode")

    # -- passthrough --
    pt = subparsers.add_parser(
        "passthrough",
        help="Direct proxy to a single LLM backend",
        description=(
            "Proxy requests to a single LLM backend via the OpenAI SDK. "
            "Optionally collects RL logging data."
        ),
    )
    _add_common_args(pt)
    _add_rl_logging_args(pt)
    pt.add_argument(
        "--disable-backend-streaming", action="store_true",
        help="Always make non-streaming requests to the backend and synthesize SSE.",
    )
    pt.set_defaults(func=_cmd_passthrough)

    # -- opencode --
    oc = subparsers.add_parser(
        "opencode",
        help="Passthrough with always-on trace collection",
        description="Proxy for OpenCode with RL logging enabled by default.",
    )
    _add_common_args(oc)
    oc.add_argument("--debug", action="store_true", help="Enable debug request/response printing")
    oc.add_argument(
        "--debug-truncate", type=int, default=0,
        help="Max chars in debug output (0 = no truncation, default: 0)",
    )
    oc.add_argument(
        "--rl-log-dir", type=str, default="./rl_data",
        help="Directory for RL data logs (default: ./rl_data)",
    )
    oc.add_argument(
        "--processor-type", type=str, default="pair",
        choices=["message_history", "pair"],
        help="Log processor type (default: pair)",
    )
    oc.add_argument(
        "--provider-id", type=str, default="openai",
        help="Provider ID for pair processor (default: openai)",
    )
    oc.add_argument(
        "--agent", type=str, default="assistant",
        help="Agent name for pair processor (default: assistant)",
    )
    oc.set_defaults(func=_cmd_opencode)

    # -- routellm --
    rl = subparsers.add_parser(
        "routellm",
        help="RouteLLM routing between strong/weak models",
        description=(
            "Route requests between a strong and weak model based on query "
            "complexity. Uses RouteLLM classifiers."
        ),
    )
    rl.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    rl.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    rl.add_argument(
        "--inbound", type=str, default=None,
        choices=[f.value for f in InboundFormat],
        help="Inbound API format (default: openai)",
    )
    rl.add_argument("--reload", action="store_true", help="Enable auto-reload")

    from nemo_switchyard.config.routellm import (
        ReasoningEffortPolicy,
        RouteLLMConfigPreset,
    )

    rl.add_argument(
        "--router-config", type=str, default=None,
        choices=[p.value for p in RouteLLMConfigPreset],
        help="Named configuration preset. Individual flags override preset values.",
    )
    rl.add_argument(
        "--strong-model", type=str, default=_UNSET,
        help="Strong (expensive) model for complex queries",
    )
    rl.add_argument(
        "--weak-model", type=str, default=_UNSET,
        help="Weak (cheap) model for simple queries",
    )
    rl.add_argument(
        "--router-type", type=str, default=_UNSET,
        choices=["bert", "causal_llm", "mf", "sw_ranking", "random"],
        help="Router algorithm (default: bert)",
    )
    rl.add_argument(
        "--threshold", type=float, default=_UNSET,
        help="Routing threshold 0.0-1.0 (default: 0.6)",
    )
    rl.add_argument(
        "--max-routing-tokens", type=int, default=_UNSET,
        help="Max tokens from the user prompt sent to the routing classifier",
    )
    rl.add_argument(
        "--router-checkpoint", type=str, default=_UNSET,
        help="HuggingFace checkpoint for the router model",
    )
    rl.add_argument(
        "--api-key", type=str, default=None,
        help="API key for the backend LLM",
    )
    rl.add_argument(
        "--api-base", type=str, default=None,
        help="Custom API base URL for the LLM backend",
    )
    rl.add_argument(
        "--no-cache-for-benchmark", action="store_true", default=False,
        help="Inject cache={no-cache: true} to disable provider caching",
    )
    rl.add_argument("--embeddings-api-base", type=str, default=None)
    rl.add_argument("--embeddings-api-key", type=str, default=None)
    rl.add_argument("--embeddings-model", type=str, default=None)
    rl.add_argument(
        "--max-context-tokens", type=int, default=_UNSET,
        help="Max input token budget (0 = disabled)",
    )
    _policy_choices = [p.value for p in ReasoningEffortPolicy]
    rl.add_argument("--strong-reasoning-policy", choices=_policy_choices, default=_UNSET)
    rl.add_argument("--weak-reasoning-policy", choices=_policy_choices, default=_UNSET)
    rl.add_argument("--strong-max-output-tokens", type=int, default=_UNSET)
    rl.add_argument("--weak-max-output-tokens", type=int, default=_UNSET)
    rl.add_argument("--strong-api-base", type=str, default=None)
    rl.add_argument("--strong-api-key", type=str, default=None)
    rl.add_argument(
        "--strong-api-format", type=str, default="openai",
        choices=["openai", "anthropic"],
    )
    rl.add_argument("--strong-model-name", type=str, default=None)
    rl.add_argument("--weak-api-base", type=str, default=None)
    rl.add_argument("--weak-api-key", type=str, default=None)
    rl.add_argument(
        "--weak-api-format", type=str, default="openai",
        choices=["openai", "anthropic"],
    )
    rl.add_argument("--weak-model-name", type=str, default=None)
    rl.add_argument("--routellm-config", type=str, default=None)
    rl.add_argument(
        "--enable-trace-logging", action="store_true", default=False,
        help="Enable per-request trace logging to JSONL files.",
    )
    rl.add_argument(
        "--trace-log-dir", type=str, default="./logs/routing_traces",
        help="Directory for trace log files (default: ./logs/routing_traces)",
    )
    rl.add_argument(
        "--trace-processor-type", type=str, default="pair",
        choices=["pair", "message_history"],
    )
    rl.set_defaults(func=_cmd_routellm)

    # -- orchestrator --
    from nemo_switchyard.config.routellm import (
        ReasoningEffortPolicy as _REPolicy,
    )
    orc = subparsers.add_parser(
        "orchestrator",
        help="Central orchestrator with specialist LLMs as agent-tools",
        description=(
            "Run an OpenAI Agents SDK orchestrator that can answer directly "
            "or delegate to specialist models via agent-as-tool."
        ),
    )
    _add_common_args(orc)
    orc.add_argument(
        "--engine", type=str, default="agents-sdk",
        choices=["agents-sdk", "langgraph"],
        help="Orchestration engine (default: agents-sdk)",
    )
    orc.add_argument(
        "--max-iterations", type=int, default=25,
        help="LangGraph graph execution step limit (default: 25)",
    )
    from nemo_switchyard.config.orchestrator.recipes import OrchestratorRecipeFactory
    orc.add_argument(
        "--preset", type=str, default=None,
        choices=OrchestratorRecipeFactory.RECIPES,
        help=(
            "Named recipe preset. Configures specialists, prompts, and "
            "descriptions automatically. Explicit flags override preset "
            "defaults."
        ),
    )
    orc.add_argument(
        "--orchestrator-model", type=str, default="openai/openai/gpt-5.2",
        help="Model id for the central orchestrator agent",
    )
    orc.add_argument(
        "--strong-model", type=str, default=None,
        help="Specialist model (strong). Omit to run without specialists.",
    )
    orc.add_argument(
        "--weak-model", type=str, default=None,
        help="Specialist model (weak). Omit to run without specialists.",
    )
    orc.add_argument(
        "--strong-description", type=str,
        default=(
            "Expert-level model for complex tasks: multi-step debugging, "
            "architectural reasoning, intricate algorithms, hard system "
            "administration, and problems requiring deep analysis."
        ),
        help="Tool description for the strong specialist",
    )
    orc.add_argument(
        "--weak-description", type=str,
        default=(
            "Fast model for routine tasks: simple shell commands, "
            "file operations, boilerplate code, straightforward lookups, "
            "and quick factual answers."
        ),
        help="Tool description for the weak specialist",
    )
    _re_choices = [p.value for p in _REPolicy]
    orc.add_argument(
        "--strong-reasoning-policy", choices=_re_choices, default="passthrough",
    )
    orc.add_argument(
        "--weak-reasoning-policy", choices=_re_choices, default="strip",
    )
    orc.add_argument("--strong-max-output-tokens", type=int, default=None)
    orc.add_argument("--weak-max-output-tokens", type=int, default=None)
    orc.add_argument(
        "--max-delegation-depth", type=int, default=3,
        help="Maximum SDK agent delegation depth (default: 3)",
    )
    orc.add_argument(
        "--api-base", type=str, default=None,
        help="Base URL for orchestrator and specialists",
    )
    orc.set_defaults(func=_cmd_orchestrator)

    # -- vllm-router --
    vr = subparsers.add_parser(
        "vllm-router",
        help="vLLM Semantic Router plugin-based routing",
        description="Route requests via a running vLLM-SR instance for classification.",
    )
    vr.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    vr.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    vr.add_argument(
        "--inbound", type=str, default=None,
        choices=[f.value for f in InboundFormat],
        help="Inbound API format (default: openai)",
    )
    vr.add_argument("--reload", action="store_true", help="Enable auto-reload")
    vr.add_argument(
        "--classification-url", type=str,
        default="http://localhost:8080/api/v1/classify/intent",
        help="vLLM-SR classification endpoint URL",
    )
    vr.add_argument(
        "--default-model", type=str,
        default="openai/openai/openai/gpt-5.2",
        help="Fallback model when classification fails",
    )
    vr.add_argument(
        "--api-base", type=str,
        default="https://inference-api.nvidia.com/v1",
        help="API base URL for the LLM backend",
    )
    vr.add_argument("--api-key", type=str, default=None, help="API key for the LLM backend")
    _default_model_mapping = json.dumps({
        "openai/gpt-5.2": "openai/openai/openai/gpt-5.2",
        "nvidia/nvidia/nemotron-3-super-v3": "openai/nvidia/nvidia/nemotron-3-super-v3",
        "nvidia/llama-3.3-nemotron-super-49b-v1.5": (
            "openai/nvidia/nvidia/llama-3.3-nemotron-super-49b-v1.5"
        ),
    })
    vr.add_argument(
        "--model-mapping", type=str, default=_default_model_mapping,
        help="JSON mapping of vLLM-SR model names to LiteLLM names",
    )
    vr.add_argument("--classification-timeout", type=float, default=10.0)
    vr.add_argument("--max-context-tokens", type=int, default=0)
    vr.add_argument("--max-output-tokens", type=int, default=32000)
    vr.add_argument("--max-classification-chars", type=int, default=0)
    vr.add_argument("--confidence-threshold", type=float, default=0.0)
    vr.add_argument("--strong-model", type=str, default="")
    vr.add_argument(
        "--agent-name", type=str, default="terminus-2",
        choices=["terminus", "terminus-2"],
    )
    vr.add_argument("--dataset", type=str, default="terminal-bench-core==0.1.1")
    vr.set_defaults(func=_cmd_vllm_router)

    # -- recipe --
    recipe = subparsers.add_parser(
        "recipe",
        help="Run a pre-built recipe",
        description="Start the server with a named, pre-configured recipe.",
    )
    recipe_sub = recipe.add_subparsers(dest="recipe_name", help="Recipe name")

    # -- recipe claude-code --
    cc = recipe_sub.add_parser(
        "claude-code",
        help="Claude Code routing: random 50/50 between strong and weak models",
        description=(
            "Start a proxy optimized for Claude Code. Accepts Anthropic Messages "
            "API format and routes requests randomly between a strong and weak "
            "model via NVIDIA Inference Hub. "
            "Connect Claude Code by setting ANTHROPIC_BASE_URL=http://localhost:4000"
        ),
    )
    cc.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    cc.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    cc.add_argument(
        "--api-key", type=str, default=None,
        help="API key for the backend (falls back to NVIDIA_API_KEY env var)",
    )
    cc.add_argument(
        "--api-base", type=str, default=None,
        help="Base URL for the backend LLM API (falls back to NVIDIA_BASE_URL env var)",
    )
    cc.add_argument(
        "--strong-model", type=str,
        default="openai/aws/anthropic/bedrock-claude-opus-4-6",
        help="Strong model for complex queries (default: bedrock-claude-opus-4-6)",
    )
    cc.add_argument(
        "--weak-model", type=str,
        default="openai/nvidia/nvidia/nemotron-3-super-v3",
        help="Weak model for simple queries (default: nemotron-3-super-v3)",
    )
    cc.add_argument(
        "--router-type", type=str, default="random",
        choices=["bert", "causal_llm", "mf", "sw_ranking", "random"],
        help="Router algorithm (default: random)",
    )
    cc.add_argument(
        "--threshold", type=float, default=0.5,
        help="Routing threshold 0.0-1.0 (default: 0.5 = 50/50 split)",
    )
    cc.add_argument(
        "--inbound", type=str, default=None,
        choices=[f.value for f in InboundFormat],
        help="Inbound API format (default: anthropic)",
    )
    cc.add_argument("--reload", action="store_true", help="Enable auto-reload")
    cc.add_argument(
        "--enable-trace-logging", action="store_true", default=False,
        help="Enable per-request trace logging to JSONL files.",
    )
    cc.add_argument(
        "--trace-log-dir", type=str, default="./logs/claude_code_traces",
        help="Directory for trace log files (default: ./logs/claude_code_traces)",
    )
    cc.add_argument(
        "--trace-processor-type", type=str, default="pair",
        choices=["pair", "message_history"],
        help="Log processor format (default: pair)",
    )
    cc.set_defaults(func=_cmd_recipe_claude_code)

    def _recipe_help(args: argparse.Namespace) -> None:
        recipe.print_help()
        raise SystemExit(1)

    recipe.set_defaults(func=_recipe_help)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Unified NemoSwitchyard server CLI."""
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
