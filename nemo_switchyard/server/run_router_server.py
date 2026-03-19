#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server with RouteLLM routing.

Uses the RouteLLM strategy to route requests between a strong and weak model
based on query complexity. Serves an OpenAI-compatible API.

Usage:
    # Default: bert router, gpt-4o (strong), gpt-4o-mini (weak), threshold 0.3
    python -m nemo_switchyard.server.run_router_server

    # Custom models and threshold
    python -m nemo_switchyard.server.run_router_server \
        --strong-model gpt-4o \
        --weak-model gpt-4o-mini \
        --router-type bert \
        --threshold 0.3

    # Custom port
    python -m nemo_switchyard.server.run_router_server --port 5000
"""

import argparse
import json
import logging
import os
from pathlib import Path

from nemo_switchyard.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig,
    ModelConfig,
    NemoSwitchyardRouteLLMStrategyConfig,
    ReasoningEffortPolicy,
    RouteLLMConfigPreset,
)
from nemo_switchyard.server.endpoints import (
    HealthEndpoint,
    OpenAIChatEndpoint,
    OpenAIResponsesEndpoint,
)
from nemo_switchyard.server.nemo_switchyard_server import NemoSwitchyardServer
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig

# Sentinel object to distinguish "user did not pass this flag" from an explicit default.
_UNSET = object()

# Default secrets file location (relative to repo root)
_REPO_ROOT = Path(__file__).parent.parent.parent
_DEFAULT_SECRETS_FILE = _REPO_ROOT / "secrets" / "secrets.json"


def _load_secrets(secrets_file: Path | None = None) -> dict:
    """Load secrets from secrets.json, returning an empty dict if not found."""
    path = secrets_file or _DEFAULT_SECRETS_FILE
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def main() -> None:
    """Run the NemoSwitchyard server with RouteLLM routing."""
    parser = argparse.ArgumentParser(
        description=(
            "NemoSwitchyard Router Server - routes requests between a strong and weak "
            "model based on query complexity. Serves /v1/chat/completions and /v1/responses."
        ),
    )
    parser.add_argument(
        "--router-config",
        type=str,
        default=None,
        choices=[p.value for p in RouteLLMConfigPreset],
        help="Named configuration preset. Individual flags override preset values.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    parser.add_argument(
        "--strong-model",
        type=str,
        default=_UNSET,
        help="Strong (expensive) model for complex queries "
        "(default: openai/openai/openai/gpt-5.2)",
    )
    parser.add_argument(
        "--weak-model",
        type=str,
        default=_UNSET,
        help="Weak (cheap) model for simple queries "
        "(default: openai/nvidia/nvidia/nemotron-3-super-preview)",
    )
    parser.add_argument(
        "--router-type",
        type=str,
        default=_UNSET,
        choices=["bert", "causal_llm", "mf", "sw_ranking", "random"],
        help="Router algorithm (default: bert). bert and causal_llm are local; "
        "mf and sw_ranking require OPENAI_API_KEY for embeddings. "
        "random routes randomly (baseline).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=_UNSET,
        help="Routing threshold 0.0-1.0 (default: 0.6). "
        "Lower = more traffic to strong model, higher = more to weak model.",
    )
    parser.add_argument(
        "--max-routing-tokens",
        type=int,
        default=_UNSET,
        help="Max tokens from the tail of the user prompt sent to the "
        "routing classifier (default: 96, 0=disable truncation).",
    )
    parser.add_argument(
        "--router-checkpoint",
        type=str,
        default=_UNSET,
        help="HuggingFace checkpoint for the router model "
        "(default: routellm/bert_mmlu_augmented). "
        "See https://huggingface.co/routellm for available checkpoints.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the backend LLM (falls back to secrets.json, then OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="Custom API base URL for the LLM backend (falls back to secrets.json)",
    )
    parser.add_argument(
        "--no-cache-for-benchmark",
        action="store_true",
        default=False,
        help="Inject cache={no-cache: true} into every request to disable "
        "provider-side caching (useful for benchmarking).",
    )
    parser.add_argument(
        "--embeddings-api-base",
        type=str,
        default=None,
        help="Base URL for embeddings API (mf/sw_ranking routers). "
        "Falls back to EMBEDDINGS_API_BASE, then OPENAI_API_BASE env var.",
    )
    parser.add_argument(
        "--embeddings-api-key",
        type=str,
        default=None,
        help="API key for embeddings API (mf/sw_ranking routers). "
        "Falls back to EMBEDDINGS_API_KEY, then OPENAI_API_KEY env var.",
    )
    parser.add_argument(
        "--embeddings-model",
        type=str,
        default=None,
        help="Embedding model name for mf/sw_ranking routers "
        "(e.g. azure/openai/text-embedding-3-small). Falls back to EMBEDDINGS_MODEL env var.",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=_UNSET,
        help="Maximum input token budget for context-window trimming. "
        "Messages are trimmed to fit within this limit. "
        "Falls back to MAX_CONTEXT_TOKENS env var. 0 = disabled (default).",
    )
    _policy_choices = [p.value for p in ReasoningEffortPolicy]
    parser.add_argument(
        "--strong-reasoning-policy",
        choices=_policy_choices,
        default=_UNSET,
        help="Reasoning effort policy for the strong model. "
        f"Choices: {', '.join(_policy_choices)} (default: from preset).",
    )
    parser.add_argument(
        "--weak-reasoning-policy",
        choices=_policy_choices,
        default=_UNSET,
        help="Reasoning effort policy for the weak model. "
        f"Choices: {', '.join(_policy_choices)} (default: from preset).",
    )
    parser.add_argument(
        "--strong-max-output-tokens",
        type=int,
        default=_UNSET,
        help="Explicit max output tokens for the strong model. "
        "Overrides litellm registry and default_max_tokens fallback.",
    )
    parser.add_argument(
        "--weak-max-output-tokens",
        type=int,
        default=_UNSET,
        help="Explicit max output tokens for the weak model. "
        "Overrides litellm registry and default_max_tokens fallback.",
    )

    # Per-model backend config (multi-backend routing)
    parser.add_argument(
        "--strong-api-base",
        type=str,
        default=None,
        help="API base URL for the strong model backend. When set, the "
        "strong model uses a direct SDK client instead of LiteLLM. "
        "Example: https://api.anthropic.com or http://localhost:8000/v1",
    )
    parser.add_argument(
        "--strong-api-key",
        type=str,
        default=None,
        help="API key for the strong model backend. Falls back to env vars.",
    )
    parser.add_argument(
        "--strong-api-format",
        type=str,
        default="openai",
        choices=["openai", "anthropic"],
        help="API format for the strong model: 'openai' (Chat Completions) "
        "or 'anthropic' (Messages API). Default: openai.",
    )
    parser.add_argument(
        "--strong-model-name",
        type=str,
        default=None,
        help="Model name override to send to the strong model backend. "
        "Useful when the backend expects a different model identifier.",
    )
    parser.add_argument(
        "--weak-api-base",
        type=str,
        default=None,
        help="API base URL for the weak model backend. When set, the "
        "weak model uses a direct SDK client instead of LiteLLM.",
    )
    parser.add_argument(
        "--weak-api-key",
        type=str,
        default=None,
        help="API key for the weak model backend. Falls back to env vars.",
    )
    parser.add_argument(
        "--weak-api-format",
        type=str,
        default="openai",
        choices=["openai", "anthropic"],
        help="API format for the weak model: 'openai' (Chat Completions) "
        "or 'anthropic' (Messages API). Default: openai.",
    )
    parser.add_argument(
        "--weak-model-name",
        type=str,
        default=None,
        help="Model name override to send to the weak model backend. "
        "Useful when the backend expects a different model identifier.",
    )

    parser.add_argument(
        "--routellm-config",
        type=str,
        default=None,
        help="Path to a YAML file with custom RouteLLM router config. "
        "Overrides --router-checkpoint when set. Example YAML: "
        '{"causal_llm": {"checkpoint_path": "routellm/causal_llm_mmlu_augmented", '
        '"model_id": "meta-llama/Meta-Llama-3-8B"}}',
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    # Trace logging
    parser.add_argument(
        "--enable-trace-logging",
        action="store_true",
        default=False,
        help="Enable per-request trace logging to JSONL files. "
        "Each request/response pair is written with full routing metadata.",
    )
    parser.add_argument(
        "--trace-log-dir",
        type=str,
        default="./logs/routing_traces",
        help="Directory for trace log files (default: ./logs/routing_traces).",
    )
    parser.add_argument(
        "--trace-processor-type",
        type=str,
        default="pair",
        choices=["pair", "message_history"],
        help="Trace format: 'pair' (OpenCode format with routing metadata) "
        "or 'message_history' (full conversation). Default: pair.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # -----------------------------------------------------------------
    # Build strategy config: preset (if any) + explicit CLI overrides
    # -----------------------------------------------------------------
    # Collect only CLI args the user actually provided (not _UNSET defaults).
    cli_overrides: dict = {}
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
        val = getattr(args, arg_name)
        if val is not _UNSET:
            cli_overrides[config_name] = val

    # Build per-model capability configs only from explicitly-provided flags.
    _strong_cfg_overrides: dict = {}
    _weak_cfg_overrides: dict = {}
    if getattr(args, "strong_reasoning_policy") is not _UNSET:
        _strong_cfg_overrides["reasoning_effort_policy"] = ReasoningEffortPolicy(
            args.strong_reasoning_policy
        )
    if getattr(args, "strong_max_output_tokens") is not _UNSET:
        _strong_cfg_overrides["max_output_tokens"] = args.strong_max_output_tokens
    if getattr(args, "weak_reasoning_policy") is not _UNSET:
        _weak_cfg_overrides["reasoning_effort_policy"] = ReasoningEffortPolicy(
            args.weak_reasoning_policy
        )
    if getattr(args, "weak_max_output_tokens") is not _UNSET:
        _weak_cfg_overrides["max_output_tokens"] = args.weak_max_output_tokens

    # Per-model backend configs (multi-backend routing)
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
        strategy_cfg = NemoSwitchyardRouteLLMStrategyConfig.from_preset(preset, **cli_overrides)
        logger.info("Using preset '%s' with %d CLI override(s)", args.router_config, len(cli_overrides))
    else:
        strategy_cfg = NemoSwitchyardRouteLLMStrategyConfig(**cli_overrides)

    # -----------------------------------------------------------------
    # Resolve API key, base URL, and port
    # -----------------------------------------------------------------
    secrets_api_key = None
    secrets_base_url = None
    secrets_port = None
    secrets = _load_secrets()
    if secrets:
        first_provider = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            secrets_api_key = first_provider.get("api_key")
            secrets_base_url = first_provider.get("base_url")
            logger.info(f"Loaded secrets from {_DEFAULT_SECRETS_FILE}")
        server_section = secrets.get("server", {})
        if isinstance(server_section, dict) and "port" in server_section:
            secrets_port = int(server_section["port"])

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or secrets_api_key
    api_base = args.api_base or secrets_base_url
    port = args.port or secrets_port or 4000

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key, add secrets/secrets.json, "
            "or set OPENAI_API_KEY environment variable."
        )

    # Set OPENAI_API_KEY env var so that the RouteLLM import (which eagerly
    # creates an OpenAI() client at module level) doesn't crash.
    if api_key and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key

    # Apply resolved credentials to the strategy config.
    strategy_cfg.api_key = api_key
    strategy_cfg.api_base = api_base

    # Resolve max_context_tokens from env var if not already set via CLI/preset.
    if strategy_cfg.max_context_tokens == 0:
        env_mct = int(os.environ.get("MAX_CONTEXT_TOKENS", "0"))
        if env_mct:
            strategy_cfg.max_context_tokens = env_mct

    # -----------------------------------------------------------------
    # Monkey-patch the RouteLLM embedding client for mf/sw_ranking routers.
    # -----------------------------------------------------------------
    embedding_routers = {"mf", "sw_ranking"}
    if strategy_cfg.router_type in embedding_routers:
        import routellm.routers.matrix_factorization.model as mf_model
        import routellm.routers.similarity_weighted.utils as sw_utils
        from openai import OpenAI

        embeddings_api_base = args.embeddings_api_base or os.environ.get(
            "EMBEDDINGS_API_BASE", os.environ.get("OPENAI_API_BASE")
        )
        embeddings_api_key = args.embeddings_api_key or os.environ.get(
            "EMBEDDINGS_API_KEY", os.environ.get("OPENAI_API_KEY")
        )

        client_kwargs = {"api_key": embeddings_api_key}
        if embeddings_api_base:
            client_kwargs["base_url"] = embeddings_api_base
        patched_client = OpenAI(**client_kwargs)
        sw_utils.OPENAI_CLIENT = patched_client
        mf_model.OPENAI_CLIENT = patched_client
        logger.info(
            "Patched RouteLLM embedding client -> %s",
            embeddings_api_base or "api.openai.com",
        )

    # -----------------------------------------------------------------
    # Load custom RouteLLM config YAML if provided
    # -----------------------------------------------------------------
    if args.routellm_config:
        import yaml

        with open(args.routellm_config) as f:
            strategy_cfg.routellm_config = yaml.safe_load(f)
        logger.info(
            "Loaded custom RouteLLM config from %s: %s",
            args.routellm_config,
            strategy_cfg.routellm_config,
        )

    # -----------------------------------------------------------------
    # Create switchyard with RouteLLM strategy + optional trace logging
    # -----------------------------------------------------------------
    from nemo_switchyard.nemo_switchyard import NemoSwitchyard
    from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
        NemoSwitchyardRouteLLMStrategy,
    )

    routellm_strategy = NemoSwitchyardRouteLLMStrategy(strategy_cfg)
    strategies = []

    if args.enable_trace_logging:
        from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import (
            NemoSwitchyardStreamingDataLoggingStrategyConfig,
        )
        from nemo_switchyard.strategy.nemo_switchyard_request_buffer_strategy import (
            NemoSwitchyardRequestBufferStrategy,
        )
        from nemo_switchyard.strategy.nemo_switchyard_streaming_data_logging_strategy import (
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

    switchyard = NemoSwitchyard(strategies)

    # Patch embedding model name on the router after construction if specified.
    embeddings_model = args.embeddings_model or os.environ.get("EMBEDDINGS_MODEL")
    if embeddings_model and strategy_cfg.router_type in embedding_routers:
        router_obj = routellm_strategy.controller.routers[strategy_cfg.router_type]
        if hasattr(router_obj, "model") and hasattr(router_obj.model, "embedding_model"):  # noqa: E501
            router_obj.model.embedding_model = embeddings_model
            logger.info("Patched embedding model -> %s", embeddings_model)

    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=[HealthEndpoint(), OpenAIChatEndpoint(), OpenAIResponsesEndpoint()],
        config=NemoSwitchyardServerConfig(host=args.host, port=port),
    )

    logger.info(f"Starting router server on {args.host}:{port}")
    logger.info(
        f"Router config: type={strategy_cfg.router_type}, threshold={strategy_cfg.threshold}, "
        f"strong={strategy_cfg.strong_model}, weak={strategy_cfg.weak_model}"
    )
    if api_base:
        logger.info(f"API base: {api_base}")
    if args.enable_trace_logging:
        logger.info(f"Trace logging: {args.trace_log_dir} (format={args.trace_processor_type})")

    server.serve(reload=args.reload)


if __name__ == "__main__":
    main()
