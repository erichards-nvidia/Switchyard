# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RouteLLM model router — classifies requests as strong/weak using RouteLLM."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from dynamo.nemo_switchyard._vendored.arg_group import ArgGroup
from dynamo.nemo_switchyard._vendored.config_base import ConfigBase
from dynamo.nemo_switchyard._vendored.utils import add_argument

from dynamo.nemo_switchyard.base import BaseModelRouter

logger = logging.getLogger(__name__)


class RouteLLMRouterConfig(ConfigBase):
    """Configuration for the RouteLLM router."""

    routellm_algorithm: str
    routellm_threshold: float
    routellm_strong_pool: str
    routellm_weak_pool: str
    checkpoint_path: Optional[str] = None
    model_path: Optional[str] = None


class RouteLLMArgGroup(ArgGroup):
    """CLI arguments specific to the RouteLLM router."""

    name = "routellm-router"

    def add_arguments(self, parser) -> None:
        g = parser.add_argument_group("RouteLLM Router Options")

        add_argument(
            g,
            flag_name="--routellm-algorithm",
            env_var="DYN_SWITCHYARD_ROUTELLM_ALGORITHM",
            default="mf",
            help="RouteLLM router algorithm (e.g., mf, bert, causal_llm, sw_ranking, random).",
        )
        add_argument(
            g,
            flag_name="--routellm-threshold",
            env_var="DYN_SWITCHYARD_ROUTELLM_THRESHOLD",
            default=0.5,
            help="RouteLLM threshold for strong vs weak classification. Higher values route more to the weak model.",
            arg_type=float,
        )
        add_argument(
            g,
            flag_name="--routellm-strong-pool",
            env_var="DYN_SWITCHYARD_ROUTELLM_STRONG_POOL",
            default="strong",
            help="Pool name to route 'strong' classified requests to.",
        )
        add_argument(
            g,
            flag_name="--routellm-weak-pool",
            env_var="DYN_SWITCHYARD_ROUTELLM_WEAK_POOL",
            default="weak",
            help="Pool name to route 'weak' classified requests to.",
        )
        add_argument(
            g,
            flag_name="--checkpoint-path",
            env_var="DYN_SWITCHYARD_CHECKPOINT_PATH",
            default=None,
            help="Path to RouteLLM router checkpoint (passed as config to Controller).",
        )


class RouteLLMRouter(BaseModelRouter):
    """Routes requests using RouteLLM classification (strong vs weak pool)."""

    def __init__(self, config: RouteLLMRouterConfig):
        self.config = config
        self.tokenizer = None
        self.controller = None
        self.executor: Optional[ThreadPoolExecutor] = None

    async def initialize(self, pool_names: List[str]) -> None:
        # Validate strong/weak pool names exist
        if self.config.routellm_strong_pool not in pool_names:
            raise ValueError(
                f"routellm_strong_pool={self.config.routellm_strong_pool!r} "
                f"not found in pool definitions: {pool_names}"
            )
        if self.config.routellm_weak_pool not in pool_names:
            raise ValueError(
                f"routellm_weak_pool={self.config.routellm_weak_pool!r} "
                f"not found in pool definitions: {pool_names}"
            )

        # Load tokenizer
        from transformers import AutoTokenizer

        logger.info(f"Loading tokenizer from {self.config.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_path)

        # Init RouteLLM Controller
        logger.info(
            f"Initializing RouteLLM controller: algorithm={self.config.routellm_algorithm}"
        )
        router_config = {}
        if self.config.checkpoint_path:
            router_config[self.config.routellm_algorithm] = {
                "checkpoint_path": self.config.checkpoint_path,
            }

        from routellm.controller import Controller

        self.controller = Controller(
            routers=[self.config.routellm_algorithm],
            strong_model=self.config.routellm_strong_pool,
            weak_model=self.config.routellm_weak_pool,
            config=router_config if router_config else None,
        )

        self.executor = ThreadPoolExecutor(max_workers=2)

    async def route(self, request: Dict[str, Any]) -> str:
        token_ids = request.get("token_ids", [])

        # Detokenize for RouteLLM classification
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)

        # RouteLLM controller.route is sync — run in executor
        loop = asyncio.get_running_loop()
        routed_model = await loop.run_in_executor(
            self.executor,
            self.controller.route,
            text,
            self.config.routellm_algorithm,
            self.config.routellm_threshold,
        )

        logger.info(
            f"Routed to {routed_model} pool "
            f"(text_len={len(text)}, algorithm={self.config.routellm_algorithm}, "
            f"threshold={self.config.routellm_threshold})"
        )
        return routed_model

    async def cleanup(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False)
            self.executor = None
        self.controller = None
        self.tokenizer = None

    @staticmethod
    def get_arg_group() -> ArgGroup:
        return RouteLLMArgGroup()

    @classmethod
    def build_config(cls, args) -> RouteLLMRouterConfig:
        return RouteLLMRouterConfig.from_cli_args(args)
