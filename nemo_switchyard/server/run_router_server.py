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
    parser.add_argument("--port", "-p", type=int, default=4000, help="Port to bind to")
    parser.add_argument(
        "--strong-model",
        type=str,
        default="openai/openai/openai/gpt-5.2-codex",
        help="Strong (expensive) model for complex queries (default: openai/openai/openai/gpt-5.2-codex)",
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
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Resolve API key and base URL with priority:
    #   1. CLI args (--api-key, --api-base)
    #   2. Environment variables (OPENAI_API_KEY)
    #   3. secrets/secrets.json (first provider found)
    secrets_api_key = None
    secrets_base_url = None
    secrets = _load_secrets()
    if secrets:
        # Use the first provider in the secrets file
        first_provider = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            secrets_api_key = first_provider.get("api_key")
            secrets_base_url = first_provider.get("base_url")
            logger.info(f"Loaded secrets from {_DEFAULT_SECRETS_FILE}")

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or secrets_api_key
    api_base = args.api_base or secrets_base_url

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key, add secrets/secrets.json, "
            "or set OPENAI_API_KEY environment variable."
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
    )

    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=[HealthEndpoint(), OpenAIChatEndpoint(), OpenAIResponsesEndpoint()],
        config=NemoSwitchyardServerConfig(host=args.host, port=args.port),
    )

    logger.info(f"Starting router server on {args.host}:{args.port}")
    logger.info(
        f"Router config: type={args.router_type}, threshold={args.threshold}, "
        f"strong={args.strong_model}, weak={args.weak_model}"
    )
    if api_base:
        logger.info(f"API base: {api_base}")

    server.serve(reload=args.reload)


if __name__ == "__main__":
    main()
