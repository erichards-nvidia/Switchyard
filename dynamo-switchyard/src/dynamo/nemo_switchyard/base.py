# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base model router abstraction for pluggable pool selection strategies."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from dynamo.nemo_switchyard._vendored.arg_group import ArgGroup


class BaseModelRouter(ABC):
    """Abstract base class for model routers that select a pool for each request.

    Model routers handle the first stage of routing: choosing which pool
    (e.g., strong vs weak) should serve a request. The second stage
    (KV-aware worker selection within a pool) is handled separately by KvRouter.
    """

    @abstractmethod
    async def initialize(self, pool_names: List[str]) -> None:
        """Async setup. Receives available pool names for validation.

        Args:
            pool_names: Names of configured pools that this router can route to.
        """
        ...

    @abstractmethod
    async def route(self, request: Dict[str, Any]) -> str:
        """Return the pool name this request should be routed to.

        Args:
            request: PreprocessedRequest dict with token_ids, model, etc.

        Returns:
            Name of the target pool.
        """
        ...

    async def cleanup(self) -> None:
        """Optional teardown hook for releasing resources."""
        pass

    @staticmethod
    @abstractmethod
    def get_arg_group() -> ArgGroup:
        """Return an ArgGroup instance for this router's CLI args.

        This is static so it can be called without instantiating the router,
        enabling two-pass argument parsing.
        """
        ...

    @classmethod
    @abstractmethod
    def build_config(cls, args):
        """Build router-specific config from parsed CLI args.

        Args:
            args: argparse.Namespace from full parse.

        Returns:
            Router-specific config object.
        """
        ...
