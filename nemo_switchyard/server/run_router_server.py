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

from nemo_switchyard.nemo_switchyard_recipes import NemoSwitchyardRecipes
from nemo_switchyard.server.nemo_switchyard_server import NemoSwitchyardServer
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig
from nemo_switchyard.server.endpoints import HealthEndpoint, OpenAIChatEndpoint, OpenAIResponsesEndpoint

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
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    parser.add_argument(
        "--strong-model",
        type=str,
        default="openai/openai/openai/gpt-5.2",
        help="Strong (expensive) model for complex queries (default: openai/openai/openai/gpt-5.2)",
    )
    parser.add_argument(
        "--weak-model",
        type=str,
        default="gpt-4o-mini",
        help="Weak (cheap) model for simple queries (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--router-type",
        type=str,
        default="bert",
        choices=["bert", "causal_llm", "mf", "sw_ranking"],
        help="Router algorithm (default: bert). bert and causal_llm are local; "
        "mf and sw_ranking require OPENAI_API_KEY for embeddings.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Routing threshold 0.0-1.0 (default: 0.7). "
        "Lower = more traffic to strong model, higher = more to weak model.",
    )
    parser.add_argument(
        "--max-routing-tokens",
        type=int,
        default=96,
        help="Max tokens from the tail of the user prompt sent to the "
        "routing classifier (default: 128, 0=disable truncation).",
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
        default=0,
        help="Maximum input token budget for context-window trimming. "
        "Messages are trimmed to fit within this limit. "
        "Falls back to MAX_CONTEXT_TOKENS env var. 0 = disabled (default).",
    )
    parser.add_argument(
        "--strong-supports-reasoning",
        action="store_true",
        default=False,
        help="Strong model supports reasoning_effort parameter.",
    )
    parser.add_argument(
        "--weak-supports-reasoning",
        action="store_true",
        default=False,
        help="Weak model supports reasoning_effort parameter.",
    )
    parser.add_argument(
        "--strong-max-output-tokens",
        type=int,
        default=None,
        help="Explicit max output tokens for the strong model. "
        "Overrides litellm registry and default_max_tokens fallback.",
    )
    parser.add_argument(
        "--weak-max-output-tokens",
        type=int,
        default=None,
        help="Explicit max output tokens for the weak model. "
        "Overrides litellm registry and default_max_tokens fallback.",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Resolve API key, base URL, and port with priority:
    #   1. CLI args (--api-key, --api-base, --port)
    #   2. Environment variables (OPENAI_API_KEY)
    #   3. secrets/secrets.json (first provider found, server.port)
    secrets_api_key = None
    secrets_base_url = None
    secrets_port = None
    secrets = _load_secrets()
    if secrets:
        # Use the first provider in the secrets file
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

    # Monkey-patch the RouteLLM embedding client for mf/sw_ranking routers.
    # These routers use a module-level OpenAI client that must point at the
    # correct embeddings endpoint.  We patch BOTH the utils module AND the
    # model module because model.py does `from ...utils import OPENAI_CLIENT`
    # which creates a local binding not updated by rebinding sw_utils.OPENAI_CLIENT.
    embedding_routers = {"mf", "sw_ranking"}
    if args.router_type in embedding_routers:
        from openai import OpenAI
        import routellm.routers.similarity_weighted.utils as sw_utils
        import routellm.routers.matrix_factorization.model as mf_model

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

    # Resolve max_context_tokens with env var fallback
    max_context_tokens = args.max_context_tokens or int(
        os.environ.get("MAX_CONTEXT_TOKENS", "0")
    )

    # Build per-model capability configs
    from nemo_switchyard.nemo_switchyard_routellm_strategy_config import ModelConfig

    strong_model_config = ModelConfig(
        supports_reasoning_effort=args.strong_supports_reasoning,
        max_output_tokens=args.strong_max_output_tokens,
    )
    weak_model_config = ModelConfig(
        supports_reasoning_effort=args.weak_supports_reasoning,
        max_output_tokens=args.weak_max_output_tokens,
    )

    # Create switchyard with RouteLLM recipe
    switchyard = NemoSwitchyardRecipes.default_routellm_recipe(
        strong_model=args.strong_model,
        weak_model=args.weak_model,
        router_type=args.router_type,
        threshold=args.threshold,
        api_base=api_base,
        api_key=api_key,
        max_routing_tokens=args.max_routing_tokens,
        no_cache_for_benchmark=args.no_cache_for_benchmark,
        max_context_tokens=max_context_tokens,
        strong_model_config=strong_model_config,
        weak_model_config=weak_model_config,
    )

    # Patch embedding model name on the router after construction if specified.
    embeddings_model = args.embeddings_model or os.environ.get("EMBEDDINGS_MODEL")
    if embeddings_model and args.router_type in embedding_routers:
        strategy = switchyard.strategies[0]  # RouteLLM strategy is the only one
        router_obj = strategy.controller.routers[args.router_type]
        if hasattr(router_obj, "model") and hasattr(router_obj.model, "embedding_model"):
            router_obj.model.embedding_model = embeddings_model
            logger.info("Patched embedding model -> %s", embeddings_model)

    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=[HealthEndpoint(), OpenAIChatEndpoint(), OpenAIResponsesEndpoint()],
        config=NemoSwitchyardServerConfig(host=args.host, port=port),
    )

    logger.info(f"Starting router server on {args.host}:{port}")
    logger.info(
        f"Router config: type={args.router_type}, threshold={args.threshold}, "
        f"strong={args.strong_model}, weak={args.weak_model}"
    )
    if api_base:
        logger.info(f"API base: {api_base}")

    server.serve(reload=args.reload)


if __name__ == "__main__":
    main()
