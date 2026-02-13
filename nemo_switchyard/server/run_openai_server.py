#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server with OpenAI format.

Uses the OpenAI Client strategy for direct SDK usage with custom endpoint support.
Optionally uses the RouteLLM strategy for intelligent model routing.
"""

import argparse
import logging
import os

from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import (
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.strategy import (
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
)
from nemo_switchyard.server.nemo_switchyard_server import NemoSwitchyardServer
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig
from nemo_switchyard.server.endpoints import HealthEndpoint, ModelsEndpoint, OpenAIChatEndpoint


def _build_routellm_strategy(args, logger):
    """Build a RouteLLM strategy from CLI args.

    Handles:
    - Monkey-patching the embedding client for mf/sw_ranking routers
    - Creating the strategy without api_base/api_key (LiteLLM resolves per provider)
    - Patching the embedding_model on the mf/sw_ranking router
    """
    from nemo_switchyard.strategy import NemoSwitchyardRouteLLMStrategy
    from nemo_switchyard.nemo_switchyard_routellm_strategy_config import (
        NemoSwitchyardRouteLLMStrategyConfig,
    )

    embedding_routers = {"mf", "sw_ranking"}

    # Monkey-patch the RouteLLM embedding client for mf/sw_ranking routers.
    # We must patch BOTH the utils module AND the model module because
    # model.py does `from ...utils import OPENAI_CLIENT` which creates a
    # local binding that is NOT updated when we rebind sw_utils.OPENAI_CLIENT.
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

    # Create config — do NOT pass api_base/api_key so LiteLLM resolves per provider
    config = NemoSwitchyardRouteLLMStrategyConfig(
        router_type=args.router_type,
        strong_model=args.strong_model,
        weak_model=args.weak_model,
        threshold=args.threshold,
        progress_bar=True,
    )
    strategy = NemoSwitchyardRouteLLMStrategy(config)

    # Monkey-patch the Controller's completion methods to omit api_base/api_key
    # when they are None.  The RouteLLM Controller always passes
    # ``api_base=self.api_base, api_key=self.api_key`` to litellm.completion,
    # but when these are None LiteLLM treats the explicit None differently than
    # "not provided" and skips the per-provider env-var lookup (e.g.
    # OPENAI_API_BASE for the openai/ prefix, HOSTED_VLLM_API_BASE for
    # hosted_vllm/).  By omitting them we let LiteLLM resolve each provider's
    # base URL from its own env var.
    from routellm.controller import completion as _llm_completion
    from routellm.controller import acompletion as _llm_acompletion

    ctrl = strategy.controller

    # text-embedding-3-small has an 8 192-token context window.
    # 1 token ≈ 4 chars on average; use 7 000 tokens (~28 000 chars) to
    # leave headroom for tokenizer variance.
    _ROUTING_MAX_CHARS = 28_000

    def _normalize_messages_for_routing(messages):
        """Prepare the last message for the embedding-based router.

        Two transformations:
        1. Flatten multipart content lists into a plain string (the mf
           router requires a string for its embedding call).
        2. Truncate to ``_ROUTING_MAX_CHARS`` so the text fits within the
           embedding model's context window.  Only the routing copy is
           truncated — the actual LLM call uses the original messages.
        """
        if not messages:
            return messages
        last = messages[-1]
        content = last.get("content")
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
                elif isinstance(part, str):
                    text_parts.append(part)
            content = " ".join(text_parts)
        if isinstance(content, str) and len(content) > _ROUTING_MAX_CHARS:
            content = content[:_ROUTING_MAX_CHARS]
        normalized = list(messages)
        normalized[-1] = {**last, "content": content}
        return normalized

    def _sanitize_params(kwargs):
        """Remove conflicting params that Bedrock/Anthropic models reject.

        AWS Bedrock does not allow ``temperature`` and ``top_p`` in the
        same request.  When both are present, keep ``temperature`` and
        drop ``top_p``.
        """
        if "temperature" in kwargs and "top_p" in kwargs:
            kwargs.pop("top_p")
        return kwargs

    def _patched_completion(*, router=None, threshold=None, **kwargs):
        if "model" in kwargs:
            router, threshold = ctrl._parse_model_name(kwargs["model"])
        ctrl._validate_router_threshold(router, threshold)
        # Skip the embedding-based routing call when the threshold makes
        # the outcome deterministic: 0.0 → always strong, 1.0 → always weak.
        if threshold <= 0.0:
            kwargs["model"] = ctrl.model_pair.strong
        elif threshold >= 1.0:
            kwargs["model"] = ctrl.model_pair.weak
        else:
            routing_messages = _normalize_messages_for_routing(kwargs["messages"])
            kwargs["model"] = ctrl._get_routed_model_for_completion(
                routing_messages, router, threshold
            )
        _sanitize_params(kwargs)
        extra = {}
        if ctrl.api_base is not None:
            extra["api_base"] = ctrl.api_base
        if ctrl.api_key is not None:
            extra["api_key"] = ctrl.api_key
        return _llm_completion(**extra, **kwargs)

    async def _patched_acompletion(*, router=None, threshold=None, **kwargs):
        if "model" in kwargs:
            router, threshold = ctrl._parse_model_name(kwargs["model"])
        ctrl._validate_router_threshold(router, threshold)
        if threshold <= 0.0:
            kwargs["model"] = ctrl.model_pair.strong
        elif threshold >= 1.0:
            kwargs["model"] = ctrl.model_pair.weak
        else:
            routing_messages = _normalize_messages_for_routing(kwargs["messages"])
            kwargs["model"] = ctrl._get_routed_model_for_completion(
                routing_messages, router, threshold
            )
        _sanitize_params(kwargs)
        extra = {}
        if ctrl.api_base is not None:
            extra["api_base"] = ctrl.api_base
        if ctrl.api_key is not None:
            extra["api_key"] = ctrl.api_key
        return await _llm_acompletion(**extra, **kwargs)

    ctrl.completion = _patched_completion
    ctrl.acompletion = _patched_acompletion
    ctrl.chat.completions.create = _patched_completion
    ctrl.chat.completions.acreate = _patched_acompletion
    logger.info("Patched Controller to omit api_base/api_key when None")

    # Patch embedding model on the router if specified
    embeddings_model = args.embeddings_model or os.environ.get("EMBEDDINGS_MODEL")
    if embeddings_model and args.router_type in embedding_routers:
        router_obj = strategy.controller.routers[args.router_type]
        if hasattr(router_obj, "model") and hasattr(router_obj.model, "embedding_model"):
            router_obj.model.embedding_model = embeddings_model
            logger.info("Patched embedding model -> %s", embeddings_model)

    return strategy


def main() -> None:
    """Run the NemoSwitchyard server with OpenAI-compatible API format."""
    parser = argparse.ArgumentParser(
        description="NemoSwitchyard Server (OpenAI format) - /v1/chat/completions endpoint"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", "-p", type=int, default=4000, help="Port to bind to")
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the backend LLM (falls back to OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Base URL for the backend LLM API (falls back to OPENAI_BASE_URL env var)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use (overrides model from incoming requests)",
    )
    parser.add_argument(
        "--enable-rl-logging",
        action="store_true",
        help="Enable RL data logging for training data collection",
    )
    parser.add_argument(
        "--rl-log-dir",
        type=str,
        default="./rl_data",
        help="Directory for RL data logs (default: ./rl_data)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    # Strategy selection
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["openai", "routellm"],
        default="openai",
        help="Strategy to use: 'openai' (default) for OpenAI client, 'routellm' for RouteLLM routing",
    )

    # RouteLLM-specific args
    parser.add_argument(
        "--router-type",
        type=str,
        default="random",
        help="RouteLLM router type: random, bert, causal_llm, mf, sw_ranking (default: random)",
    )
    parser.add_argument(
        "--strong-model",
        type=str,
        default="gpt-4",
        help="Strong model for RouteLLM routing (default: gpt-4)",
    )
    parser.add_argument(
        "--weak-model",
        type=str,
        default="gpt-3.5-turbo",
        help="Weak model for RouteLLM routing (default: gpt-3.5-turbo)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="RouteLLM routing threshold 0.0-1.0 (default: 0.3)",
    )
    parser.add_argument(
        "--embeddings-api-base",
        type=str,
        default=None,
        help="Base URL for embeddings API (mf/sw_ranking routers)",
    )
    parser.add_argument(
        "--embeddings-api-key",
        type=str,
        default=None,
        help="API key for embeddings API (mf/sw_ranking routers)",
    )
    parser.add_argument(
        "--embeddings-model",
        type=str,
        default=None,
        help="Embedding model name (mf/sw_ranking routers, e.g. azure/openai/text-embedding-3-small)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Build strategy chain
    strategies = []

    # Add request buffer if RL logging is enabled
    if args.enable_rl_logging:
        strategies.append(NemoSwitchyardRequestBufferStrategy())

    if args.strategy == "routellm":
        # RouteLLM strategy — replaces OpenAI client strategy
        routellm_strategy = _build_routellm_strategy(args, logger)
        strategies.append(routellm_strategy)
        logger.info(
            "Using RouteLLM strategy: router=%s, strong=%s, weak=%s, threshold=%s",
            args.router_type,
            args.strong_model,
            args.weak_model,
            args.threshold,
        )
    else:
        # Default: OpenAI client strategy
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
        base_url = args.base_url or os.environ.get("OPENAI_BASE_URL")

        if not api_key:
            logger.warning(
                "No API key provided. Set --api-key or OPENAI_API_KEY environment variable."
            )

        openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
            api_key=api_key,
            base_url=base_url,
            model=args.model,
        )
        strategies.append(NemoSwitchyardOpenAIClientStrategy(openai_config))

        if base_url:
            logger.info(f"Backend URL: {base_url}")
        if args.model:
            logger.info(f"Model override: {args.model}")

    # Add RL logging if enabled
    if args.enable_rl_logging:
        streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=args.rl_log_dir,
        )
        strategies.append(NemoSwitchyardStreamingDataLoggingStrategy(streaming_config))

    switchyard = NemoSwitchyard(strategies)
    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=[HealthEndpoint(), ModelsEndpoint(), OpenAIChatEndpoint()],
        config=NemoSwitchyardServerConfig(host=args.host, port=args.port),
    )

    logger.info(f"Starting server on {args.host}:{args.port}")

    server.serve(reload=args.reload)


if __name__ == "__main__":
    main()
