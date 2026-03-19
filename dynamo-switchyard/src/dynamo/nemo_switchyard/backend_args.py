# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base Switchyard configuration — shared args independent of model router choice."""

from typing import Dict, List, Optional

from dynamo.nemo_switchyard._vendored.arg_group import ArgGroup
from dynamo.nemo_switchyard._vendored.config_base import ConfigBase
from dynamo.nemo_switchyard._vendored.utils import add_argument

from .routers import list_model_routers


class SwitchyardBaseArgGroup(ArgGroup):
    """CLI argument group for base Switchyard options (router-agnostic)."""

    name = "nemo-switchyard-base"

    def add_arguments(self, parser) -> None:
        g = parser.add_argument_group("Nemo Switchyard Options")

        add_argument(
            g,
            flag_name="--model-name",
            env_var="DYN_SWITCHYARD_MODEL_NAME",
            default=None,
            help="Model name for registration (must match workers).",
        )
        add_argument(
            g,
            flag_name="--model-path",
            env_var="DYN_SWITCHYARD_MODEL_PATH",
            default=None,
            help="Path or HuggingFace ID for tokenizer.",
        )
        add_argument(
            g,
            flag_name="--namespace",
            env_var="DYN_NAMESPACE",
            default="dynamo",
            help="Dynamo namespace for the combined router.",
        )
        add_argument(
            g,
            flag_name="--component-name",
            env_var="DYN_SWITCHYARD_COMPONENT_NAME",
            default="nemo_switchyard",
            help="Component name for the combined router.",
        )
        add_argument(
            g,
            flag_name="--pool",
            env_var=None,
            default=None,
            help=(
                "Pool definition in the format 'name=namespace.component.endpoint'. "
                "Can be specified multiple times for multiple pools. "
                "Example: --pool strong=dynamo.strong_vllm.generate --pool weak=dynamo.weak_vllm.generate"
            ),
            action="append",
            dest="pools",
        )
        add_argument(
            g,
            flag_name="--pool-model-path",
            env_var=None,
            default=None,
            help=(
                "Per-pool tokenizer model path in the format 'pool_name=model_path'. "
                "Can be specified multiple times. Pools without an explicit mapping "
                "fall back to the global --model-path. "
                "Example: --pool-model-path strong=meta-llama/Llama-3-70B"
            ),
            action="append",
            dest="pool_model_paths",
        )
        add_argument(
            g,
            flag_name="--model-router",
            env_var="DYN_SWITCHYARD_MODEL_ROUTER",
            default="routellm",
            help=f"Model router strategy for pool selection. Available: {list_model_routers()}",
        )
        add_argument(
            g,
            flag_name="--pool-max-tokens",
            env_var=None,
            default=None,
            help=(
                "Per-pool max_tokens default in the format 'pool_name=N'. "
                "Applied when the request does not specify max_tokens. "
                "Prevents workers with low defaults (e.g. 32 tokens) from "
                "generating truncated output. "
                "Can be specified multiple times. "
                "Example: --pool-max-tokens strong=16384 --pool-max-tokens weak=4096"
            ),
            action="append",
            dest="pool_max_tokens_raw",
        )
        add_argument(
            g,
            flag_name="--default-max-tokens",
            env_var="DYN_SWITCHYARD_DEFAULT_MAX_TOKENS",
            default=0,
            help=(
                "Global fallback max_tokens when neither the request nor "
                "--pool-max-tokens provides a value. 0 = no override (use worker default)."
            ),
            arg_type=int,
        )

        # Reuse all --router-* KV flags from DynamoRouterArgGroup
        from dynamo.nemo_switchyard._vendored.router_backend_args import DynamoRouterArgGroup

        DynamoRouterArgGroup().add_arguments(parser)


class SwitchyardBaseConfig(ConfigBase):
    """Typed configuration for base Switchyard options (router-agnostic)."""

    namespace: str
    component_name: str
    model_name: Optional[str] = None
    model_path: Optional[str] = None
    pools: Optional[List[str]] = None  # raw --pool strings from CLI
    pool_endpoints: Dict[str, str] = None  # type: ignore[assignment]
    pool_model_paths: Optional[List[str]] = None  # raw --pool-model-path strings from CLI
    pool_tokenizer_paths: Dict[str, str] = None  # type: ignore[assignment]  # pool_name → model_path
    model_router: str = "routellm"
    pool_max_tokens_raw: Optional[List[str]] = None  # raw --pool-max-tokens strings from CLI
    pool_max_tokens: Dict[str, int] = None  # type: ignore[assignment]  # pool_name → max_tokens
    default_max_tokens: int = 0

    # --endpoint from DynamoRouterArgGroup (unused here, but captured to avoid from_cli_args errors)
    endpoint: Optional[str] = None

    # Router fields (populated by DynamoRouterArgGroup)
    router_block_size: int
    router_kv_overlap_score_weight: float
    router_temperature: float
    router_use_kv_events: bool
    router_replica_sync: bool
    router_snapshot_threshold: int
    router_reset_states: bool
    router_durable_kv_events: bool
    router_track_active_blocks: bool
    router_assume_kv_reuse: bool
    router_track_output_blocks: bool
    router_ttl_secs: float
    router_max_tree_size: int
    router_prune_target_ratio: float
    router_event_threads: int

    def validate(self) -> None:
        """Validate config invariants."""
        if not self.model_name or not self.model_name.strip():
            raise ValueError(
                "model_name must be set via --model-name or DYN_SWITCHYARD_MODEL_NAME"
            )
        if not self.model_path or not self.model_path.strip():
            raise ValueError(
                "model_path must be set via --model-path or DYN_SWITCHYARD_MODEL_PATH"
            )

        # Parse --pool flags into pool_endpoints dict
        pools_raw = getattr(self, "pools", None) or []
        pool_endpoints: Dict[str, str] = {}
        for pool_str in pools_raw:
            if "=" not in pool_str:
                raise ValueError(
                    f"Invalid --pool format: {pool_str!r}. "
                    "Expected 'name=namespace.component.endpoint'"
                )
            name, endpoint = pool_str.split("=", 1)
            name = name.strip()
            endpoint = endpoint.strip()
            if not name or not endpoint:
                raise ValueError(
                    f"Invalid --pool format: {pool_str!r}. "
                    "Name and endpoint must be non-empty."
                )
            parts = endpoint.split(".")
            if len(parts) != 3:
                raise ValueError(
                    f"Invalid pool endpoint format: {endpoint!r}. "
                    "Expected 'namespace.component.endpoint'"
                )
            pool_endpoints[name] = endpoint
        self.pool_endpoints = pool_endpoints

        if not self.pool_endpoints:
            raise ValueError(
                "At least one --pool must be specified "
                "(e.g., --pool strong=dynamo.strong_vllm.generate)"
            )

        # Parse --pool-model-path flags into pool_tokenizer_paths dict
        pool_model_paths_raw = getattr(self, "pool_model_paths", None) or []
        pool_tokenizer_paths: Dict[str, str] = {}
        for pmp_str in pool_model_paths_raw:
            if "=" not in pmp_str:
                raise ValueError(
                    f"Invalid --pool-model-path format: {pmp_str!r}. "
                    "Expected 'pool_name=model_path'"
                )
            name, path = pmp_str.split("=", 1)
            name = name.strip()
            path = path.strip()
            if not name or not path:
                raise ValueError(
                    f"Invalid --pool-model-path format: {pmp_str!r}. "
                    "Pool name and model path must be non-empty."
                )
            if name not in self.pool_endpoints:
                raise ValueError(
                    f"--pool-model-path references unknown pool '{name}'. "
                    f"Available pools: {list(self.pool_endpoints.keys())}"
                )
            pool_tokenizer_paths[name] = path

        # Default: pools without an explicit mapping use the global --model-path
        for pool_name in self.pool_endpoints:
            if pool_name not in pool_tokenizer_paths:
                pool_tokenizer_paths[pool_name] = self.model_path
        self.pool_tokenizer_paths = pool_tokenizer_paths

        # Parse --pool-max-tokens flags into pool_max_tokens dict
        pmt_raw = getattr(self, "pool_max_tokens_raw", None) or []
        pool_max_tokens: Dict[str, int] = {}
        for pmt_str in pmt_raw:
            if "=" not in pmt_str:
                raise ValueError(
                    f"Invalid --pool-max-tokens format: {pmt_str!r}. "
                    "Expected 'pool_name=N'"
                )
            name, val = pmt_str.split("=", 1)
            name = name.strip()
            val = val.strip()
            if not name or not val:
                raise ValueError(
                    f"Invalid --pool-max-tokens format: {pmt_str!r}. "
                    "Pool name and value must be non-empty."
                )
            if name not in self.pool_endpoints:
                raise ValueError(
                    f"--pool-max-tokens references unknown pool '{name}'. "
                    f"Available pools: {list(self.pool_endpoints.keys())}"
                )
            try:
                pool_max_tokens[name] = int(val)
            except ValueError:
                raise ValueError(
                    f"--pool-max-tokens value must be an integer, got: {val!r}"
                )
        self.pool_max_tokens = pool_max_tokens
