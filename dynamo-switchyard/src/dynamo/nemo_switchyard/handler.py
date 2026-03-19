# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Generic Switchyard Handler — pluggable model router + KV-aware routing.

Flow:
1. Model router selects a pool (e.g., strong / weak)
2. KV-route within that pool to the best worker
"""

import logging
from typing import Any, AsyncGenerator, Dict, Optional

from transformers import AutoTokenizer

from dynamo.llm import KvRouterConfig

try:
    from dynamo.llm import KvRouter
except ImportError:
    from dynamo.llm import KvPushRouter as KvRouter
from dynamo.runtime import DistributedRuntime

from .backend_args import SwitchyardBaseConfig
from .base import BaseModelRouter

logger = logging.getLogger(__name__)


class SwitchyardHandler:
    """Combines pluggable model-level pool selection with per-pool KV-aware routing."""

    def __init__(
        self,
        runtime: DistributedRuntime,
        model_router: BaseModelRouter,
        config: SwitchyardBaseConfig,
        kv_router_config: KvRouterConfig,
    ):
        self.runtime = runtime
        self.model_router = model_router
        self.config = config
        self.kv_router_config = kv_router_config
        self.pools: Dict[str, KvRouter] = {}
        self.frontend_tokenizer: Optional[AutoTokenizer] = None
        self.pool_tokenizers: Dict[str, AutoTokenizer] = {}
        self._pools_needing_retokenization: set = set()

    async def initialize(self) -> None:
        """Initialize per-pool KvRouters, load per-pool tokenizers, then the model router."""

        # Load per-pool tokenizers
        frontend_model_path = self.config.model_path
        self.frontend_tokenizer = AutoTokenizer.from_pretrained(frontend_model_path)
        logger.info(f"Loaded frontend tokenizer from '{frontend_model_path}'")

        # Build a cache so we don't load the same model_path twice
        tokenizer_cache: Dict[str, AutoTokenizer] = {
            frontend_model_path: self.frontend_tokenizer
        }

        for pool_name, pool_model_path in self.config.pool_tokenizer_paths.items():
            if pool_model_path == frontend_model_path:
                # Same tokenizer as frontend — no re-tokenization needed
                self.pool_tokenizers[pool_name] = self.frontend_tokenizer
            else:
                if pool_model_path not in tokenizer_cache:
                    logger.info(
                        f"Loading tokenizer for pool '{pool_name}' from '{pool_model_path}'"
                    )
                    tokenizer_cache[pool_model_path] = AutoTokenizer.from_pretrained(
                        pool_model_path
                    )
                self.pool_tokenizers[pool_name] = tokenizer_cache[pool_model_path]
                self._pools_needing_retokenization.add(pool_name)

        if self._pools_needing_retokenization:
            logger.info(
                f"Pools requiring re-tokenization: {self._pools_needing_retokenization}"
            )

        # Create a KvRouter per pool
        for pool_name, endpoint_path in self.config.pool_endpoints.items():
            logger.info(f"Initializing KvRouter for pool '{pool_name}': {endpoint_path}")
            worker_endpoint = self.runtime.endpoint(endpoint_path)
            await worker_endpoint.client()

            kv_router = KvRouter(
                endpoint=worker_endpoint,
                block_size=self.config.router_block_size,
                kv_router_config=self.kv_router_config,
            )
            self.pools[pool_name] = kv_router
            logger.info(f"Pool '{pool_name}' ready")

        # Initialize model router with available pool names
        await self.model_router.initialize(list(self.pools.keys()))

        logger.info(
            f"SwitchyardHandler initialized with {len(self.pools)} pools: "
            f"{list(self.pools.keys())}"
        )

    def _ensure_max_tokens(
        self, stop_conditions: Dict[str, Any], pool_name: str,
    ) -> Dict[str, Any]:
        """Set a default max_tokens when the request omits it.

        Priority:
          1. Request's own max_tokens (if > 0, kept as-is)
          2. Per-pool override from --pool-max-tokens
          3. Global fallback from --default-max-tokens
          4. No change (let the worker use its own default)
        """
        current = stop_conditions.get("max_tokens") or 0
        if current > 0:
            return stop_conditions

        pool_max = self.config.pool_max_tokens.get(pool_name) if self.config.pool_max_tokens else None
        default_max = getattr(self.config, "default_max_tokens", 0)

        new_max = pool_max or default_max
        if new_max and new_max > 0:
            stop_conditions = dict(stop_conditions)
            stop_conditions["max_tokens"] = new_max
            logger.info(
                "Applied max_tokens=%d for pool '%s' (%s)",
                new_max,
                pool_name,
                "per-pool" if pool_max else "global default",
            )

        return stop_conditions

    async def generate(
        self, request: Dict[str, Any]
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Route a request: model router → pool selection → KV-aware worker routing.

        Args:
            request: PreprocessedRequest dict with token_ids, model, etc.

        Yields:
            LLMEngineOutput dicts from the selected worker.
        """
        # 1. Model router selects pool
        pool_name = await self.model_router.route(request)

        kv_router = self.pools.get(pool_name)
        if kv_router is None:
            raise RuntimeError(
                f"Model router returned unknown pool '{pool_name}'. "
                f"Available pools: {list(self.pools.keys())}"
            )

        # 2. Re-tokenize if pool uses a different tokenizer than the frontend
        token_ids = request.get("token_ids", [])
        if pool_name in self._pools_needing_retokenization:
            text = self.frontend_tokenizer.decode(token_ids, skip_special_tokens=False)
            pool_tokenizer = self.pool_tokenizers[pool_name]
            token_ids = pool_tokenizer.encode(text, add_special_tokens=False)
            logger.debug(
                f"Re-tokenized for pool '{pool_name}': "
                f"{len(request.get('token_ids', []))} -> {len(token_ids)} tokens"
            )

        # 3. Apply per-pool max_tokens default
        stop_conditions = self._ensure_max_tokens(
            request.get("stop_conditions", {}), pool_name,
        )

        # 4. Build preprocessed request for KvRouter
        routing = request.get("routing")
        dp_rank = request.get("dp_rank")
        if routing is None and dp_rank is not None:
            routing = {"dp_rank": dp_rank}

        preprocessed_request = {
            "model": request.get("model", "unknown"),
            "token_ids": token_ids,
            "stop_conditions": stop_conditions,
            "sampling_options": request.get("sampling_options", {}),
            "output_options": request.get("output_options", {}),
            "eos_token_ids": request.get("eos_token_ids", []),
            "annotations": request.get("annotations", []),
            "routing": routing,
            "router_config_override": request.get("router_config_override"),
            "prefill_result": request.get("prefill_result"),
            "bootstrap_info": request.get("bootstrap_info"),
            "extra_args": request.get("extra_args"),
        }

        # 4. KV-route within the selected pool and stream results
        async for worker_output in await kv_router.generate_from_request(
            preprocessed_request
        ):
            llm_engine_output = {
                "token_ids": worker_output.get("token_ids", []),
                "tokens": worker_output.get("tokens"),
                "text": worker_output.get("text"),
                "cum_log_probs": worker_output.get("cum_log_probs"),
                "log_probs": worker_output.get("log_probs"),
                "top_logprobs": worker_output.get("top_logprobs"),
                "finish_reason": worker_output.get("finish_reason"),
                "stop_reason": worker_output.get("stop_reason"),
                "index": worker_output.get("index"),
                "disaggregated_params": worker_output.get("disaggregated_params"),
                "extra_args": worker_output.get("extra_args"),
                "completion_usage": worker_output.get("completion_usage"),
            }
            yield llm_engine_output

    async def cleanup(self) -> None:
        """Release resources."""
        await self.model_router.cleanup()
        logger.info("SwitchyardHandler cleaned up")
