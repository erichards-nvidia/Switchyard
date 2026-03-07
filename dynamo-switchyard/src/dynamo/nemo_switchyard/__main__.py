# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Combined Switchyard + KV Router Service

Usage: python -m dynamo.nemo_switchyard \
    --model-name <model> --model-path <path> \
    --pool strong=ns.comp.endpoint --pool weak=ns.comp.endpoint \
    --model-router routellm [--routellm-algorithm mf] [--routellm-threshold 0.5] \
    [--router-block-size 128] [router args...]

This service collapses the Switchyard + KV Router into a single component:
  Frontend -> Combined Router (hop 1) -> Worker (hop 2)

The model router (--model-router) selects which pool to use, then KV-aware
routing picks the best worker within that pool.
"""

import argparse
import logging

import uvloop

from dynamo.llm import ModelInput, ModelType

try:
    from dynamo.llm import register_model
except ImportError:
    from dynamo.llm import register_llm as register_model
from dynamo.nemo_switchyard._vendored.router_args import build_kv_router_config
from dynamo.runtime import DistributedRuntime, dynamo_worker
from dynamo.runtime.logging import configure_dynamo_logging

from .backend_args import SwitchyardBaseArgGroup, SwitchyardBaseConfig
from .handler import SwitchyardHandler
from .routers import get_model_router_class

configure_dynamo_logging()
logger = logging.getLogger(__name__)


def parse_args():
    """Two-pass argument parsing: base args first, then router-specific args."""
    parser = argparse.ArgumentParser(
        description=(
            "Dynamo Combined Switchyard + KV Router: "
            "pluggable pool selection with per-pool KV-aware routing"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # Pass 1: add base args and determine which router is selected
    SwitchyardBaseArgGroup().add_arguments(parser)
    known_args, _ = parser.parse_known_args()

    router_cls = get_model_router_class(known_args.model_router)

    # Pass 2: add selected router's args, then full parse
    router_cls.get_arg_group().add_arguments(parser)
    args = parser.parse_args()

    base_config = SwitchyardBaseConfig.from_cli_args(args)
    base_config.validate()
    return base_config, router_cls, args


@dynamo_worker()
async def worker(runtime: DistributedRuntime):
    """Main worker function for the combined Switchyard + KV Router service."""

    base_config, router_cls, args = parse_args()
    logger.info("Starting Combined Switchyard + KV Router Service")
    logger.info(f"Model: {base_config.model_name} (tokenizer: {base_config.model_path})")
    logger.info(f"Pools: {base_config.pool_endpoints}")
    logger.info(f"Model router: {base_config.model_router}")

    # Build router-specific config and instantiate router
    router_config = router_cls.build_config(args)
    model_router = router_cls(router_config)

    kv_router_config = build_kv_router_config(base_config)

    handler = SwitchyardHandler(
        runtime=runtime,
        model_router=model_router,
        config=base_config,
        kv_router_config=kv_router_config,
    )
    await handler.initialize()

    # Create endpoint and register as a worker
    generate_endpoint = runtime.endpoint(
        f"{base_config.namespace}.{base_config.component_name}.generate"
    )

    await register_model(
        model_input=ModelInput.Tokens,
        model_type=ModelType.Chat | ModelType.Completions,
        endpoint=generate_endpoint,
        model_path=base_config.model_path,
        model_name=base_config.model_name,
    )
    logger.info(
        f"Registered endpoint: {base_config.namespace}.{base_config.component_name}.generate"
    )

    logger.info("Combined Switchyard ready - serving endpoint...")

    try:
        await generate_endpoint.serve_endpoint(
            handler.generate,
            graceful_shutdown=True,
            metrics_labels=[("service", "nemo_switchyard")],
        )
    except Exception as e:
        logger.error(f"Failed to serve endpoint: {e}")
        raise
    finally:
        await handler.cleanup()
        logger.info("Combined Switchyard Service shutting down")


def main():
    """Entry point for the combined Switchyard + KV Router service."""
    uvloop.run(worker())


if __name__ == "__main__":
    main()
