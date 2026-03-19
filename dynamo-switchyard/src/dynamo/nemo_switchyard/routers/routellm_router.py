# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RouteLLM model router — classifies requests as strong/weak using RouteLLM.

Multi-turn awareness
--------------------
RouteLLM classifiers are trained on single user queries.  In multi-turn
conversations the Dynamo frontend renders the *entire* message history
(system, user, assistant, tool results) into a flat token sequence before
the switchyard sees it.  Feeding that whole blob to the classifier produces
noisy routing decisions.

At init time we probe the tokenizer's chat template to discover the
user-turn header pattern (e.g. ``<|start_header_id|>user<|end_header_id|>``
for Llama 3, ``<|im_start|>user`` for ChatML).  At routing time we decode
with special tokens preserved, ``rfind`` the last user header, and extract
just that turn's content — giving the classifier the clean, single-query
input it was trained on.
"""

import asyncio
import logging
import threading
import time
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
    routellm_max_routing_tokens: int = 0
    routellm_enable_stats: bool = True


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
        add_argument(
            g,
            flag_name="--routellm-max-routing-tokens",
            env_var="DYN_SWITCHYARD_ROUTELLM_MAX_ROUTING_TOKENS",
            default=0,
            help=(
                "Max tokens to send to the routing classifier. "
                "Keeps the tail (most recent text). 0 = no limit."
            ),
            arg_type=int,
        )
        add_argument(
            g,
            flag_name="--routellm-enable-stats",
            env_var="DYN_SWITCHYARD_ROUTELLM_ENABLE_STATS",
            default=True,
            help="Track routing statistics (request counts, overhead latency).",
            arg_type=bool,
        )


class RoutingStats:
    """Thread-safe routing statistics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.strong_count: int = 0
        self.weak_count: int = 0
        self.overhead_total_ms: float = 0.0
        self.overhead_min_ms: float = float("inf")
        self.overhead_max_ms: float = 0.0

    @property
    def total_requests(self) -> int:
        return self.strong_count + self.weak_count

    def record(self, pool: str, strong_pool: str, overhead_ms: float) -> None:
        with self._lock:
            if pool == strong_pool:
                self.strong_count += 1
            else:
                self.weak_count += 1
            self.overhead_total_ms += overhead_ms
            if overhead_ms < self.overhead_min_ms:
                self.overhead_min_ms = overhead_ms
            if overhead_ms > self.overhead_max_ms:
                self.overhead_max_ms = overhead_ms

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            total = self.total_requests
            return {
                "total_requests": total,
                "strong": {
                    "count": self.strong_count,
                    "pct": round(self.strong_count / total * 100, 1) if total else 0.0,
                },
                "weak": {
                    "count": self.weak_count,
                    "pct": round(self.weak_count / total * 100, 1) if total else 0.0,
                },
                "overhead_ms": {
                    "avg": round(self.overhead_total_ms / total, 2) if total else 0.0,
                    "min": round(self.overhead_min_ms, 2) if total else 0.0,
                    "max": round(self.overhead_max_ms, 2),
                },
            }


class RouteLLMRouter(BaseModelRouter):
    """Routes requests using RouteLLM classification (strong vs weak pool).

    Probes the tokenizer's chat template at init to discover user-turn
    boundaries, then extracts the last user message from the rendered
    token sequence for classification — matching what RouteLLM's own
    ``Controller.completion()`` does with ``messages[-1]["content"]``.
    """

    def __init__(self, config: RouteLLMRouterConfig):
        self.config = config
        self.tokenizer = None
        self.controller = None
        self.executor: Optional[ThreadPoolExecutor] = None
        # Discovered at init via _discover_user_turn_header()
        self._user_turn_header: Optional[str] = None
        # Stats (created in initialize if enabled)
        self._stats: Optional[RoutingStats] = None

    # ------------------------------------------------------------------
    # Chat-template probing
    # ------------------------------------------------------------------

    def _discover_user_turn_header(self) -> None:
        """Probe the chat template to find the user turn header pattern.

        Renders a known 3-message conversation and locates the text
        between the assistant content and the second user content — that
        substring is the header that precedes every user turn in a
        rendered conversation.

        Works for any chat template (Llama 3, ChatML, Gemma, Phi, etc.)
        without hardcoding patterns.
        """
        PROBE = "<<<SWITCHYARD_PROBE>>>"
        try:
            rendered = self.tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": f"{PROBE}_UA"},
                    {"role": "assistant", "content": f"{PROBE}_ASST"},
                    {"role": "user", "content": f"{PROBE}_UB"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            # Header = text between end of assistant content and start
            # of the second user content.
            asst_end = rendered.index(f"{PROBE}_ASST") + len(f"{PROBE}_ASST")
            ub_start = rendered.index(f"{PROBE}_UB")
            if ub_start > asst_end:
                self._user_turn_header = rendered[asst_end:ub_start]
                logger.info(
                    "Discovered user turn header from chat template (len=%d)",
                    len(self._user_turn_header),
                )
        except Exception:
            logger.warning(
                "Could not discover user turn header from chat template; "
                "will fall back to full-text classification",
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Tail truncation
    # ------------------------------------------------------------------

    def _truncate_for_classifier(self, text: str) -> str:
        """Truncate *text* to at most ``max_routing_tokens`` tokens (tail).

        Keeps the tail (most recent text) which is most relevant for
        classification.  No-op when ``max_routing_tokens`` is 0.
        """
        max_tokens = getattr(self.config, "routellm_max_routing_tokens", 0)
        if not max_tokens or max_tokens <= 0:
            return text
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return text
        original_len = len(token_ids)
        token_ids = token_ids[-max_tokens:]
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        logger.info(
            "Truncated classifier input: %d -> %d tokens (tail)",
            original_len, max_tokens,
        )
        return text

    # ------------------------------------------------------------------
    # User-turn extraction
    # ------------------------------------------------------------------

    def _extract_last_user_turn(self, token_ids: List[int]) -> str:
        """Extract the last user message from a rendered token sequence.

        Decodes with special tokens preserved, finds the last occurrence
        of the user-turn header, and returns just the user content with
        template markup stripped.  Falls back to the old behaviour
        (full decoded text) when the header was not discovered or is not
        found in the sequence.
        """
        if self._user_turn_header is None:
            # Fallback: old behaviour
            return self.tokenizer.decode(token_ids, skip_special_tokens=True)

        full_text = self.tokenizer.decode(token_ids, skip_special_tokens=False)
        idx = full_text.rfind(self._user_turn_header)
        if idx < 0:
            return self.tokenizer.decode(token_ids, skip_special_tokens=True)

        content = full_text[idx + len(self._user_turn_header):]

        # Strip trailing special tokens (EOT, next-role header, etc.)
        first_special = len(content)
        for token in self.tokenizer.all_special_tokens:
            pos = content.find(token)
            if 0 <= pos < first_special:
                first_special = pos
        content = content[:first_special].strip()

        if not content:
            # Empty extraction (e.g. image-only turn) — fall back
            return self.tokenizer.decode(token_ids, skip_special_tokens=True)

        return content

    # ------------------------------------------------------------------
    # BaseModelRouter interface
    # ------------------------------------------------------------------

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

        # Discover user turn header for multi-turn extraction
        self._discover_user_turn_header()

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

        # Stats
        if getattr(self.config, "routellm_enable_stats", True):
            self._stats = RoutingStats()
            logger.info("Routing stats enabled")

    async def route(self, request: Dict[str, Any]) -> str:
        t0 = time.monotonic()
        token_ids = request.get("token_ids", [])

        # Extract just the last user turn for classification
        text = self._extract_last_user_turn(token_ids)

        # Tail-truncate to limit classifier input size
        text = self._truncate_for_classifier(text)

        # RouteLLM controller.route is sync — run in executor
        loop = asyncio.get_running_loop()
        routed_model = await loop.run_in_executor(
            self.executor,
            self.controller.route,
            text,
            self.config.routellm_algorithm,
            self.config.routellm_threshold,
        )

        overhead_ms = (time.monotonic() - t0) * 1000

        # Record stats
        if self._stats is not None:
            self._stats.record(
                routed_model, self.config.routellm_strong_pool, overhead_ms,
            )
            stats = self._stats.to_dict()
            logger.info(
                f"Routed to {routed_model} pool "
                f"(extracted_len={len(text)}, total_tokens={len(token_ids)}, "
                f"overhead={overhead_ms:.1f}ms, "
                f"cumulative: {stats['total_requests']} reqs "
                f"strong={stats['strong']['pct']}%% / "
                f"weak={stats['weak']['pct']}%%)"
            )
        else:
            logger.info(
                f"Routed to {routed_model} pool "
                f"(extracted_len={len(text)}, total_tokens={len(token_ids)}, "
                f"algorithm={self.config.routellm_algorithm}, "
                f"threshold={self.config.routellm_threshold})"
            )

        return routed_model

    def get_routing_stats(self) -> Optional[Dict[str, Any]]:
        """Return a snapshot of routing statistics, or None if disabled."""
        return self._stats.to_dict() if self._stats is not None else None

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
