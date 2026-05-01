# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Random-routing :class:`MiddlewareFactory` for the IGW path.

IGW counterpart of :class:`RandomRoutingFactory`. The host (NMP IGW)
owns its own LLM backend, so routing happens in request processors —
not inside an :class:`LLMBackend` like the standalone path.

Format translation is a separate middleware (``TranslateFactory``) so
Platform can compose routing and translation independently.

Bundle shape:

| Slot              | RandomRoutingIGWFactory |
|-------------------| ----------------------- |
| request_pipeline  | [RandomRoutingIGW]      |
| backend           | None (host owns it)     |
| response_pipeline | []  (empty)             |
| translator        | None (host owns it)     |

Config reuses ``RandomRoutingConfig`` from the standalone factory.
Both paths use the same config shape — the difference is the bundle
the factory returns (standalone has backend + translator; IGW is
processor-only).

Importing this module registers ``RandomRoutingIGWFactory`` under
``"random_routing_igw"`` in the process-wide registry.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel

from switchyard.lib.factories.random_routing.factory import (
    RandomRoutingConfig,
)
from switchyard.lib.processors.random_routing_request_processor import (
    RandomRoutingIGWRequestProcessor,
)
from switchyard.lib.processors.stats_request_processor import (
    StatsRequestProcessor,
)
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.registry import BaseMiddlewareFactory, register
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator

# Re-export for backward compatibility
RandomRoutingIGWConfig = RandomRoutingConfig


class RandomRoutingIGWFactory(BaseMiddlewareFactory[RandomRoutingConfig]):
    """Builds the processor-only random-routing chain for IGW hosts.

    Reuses ``RandomRoutingConfig`` from the standalone factory to
    avoid duplication. The difference is in the bundle shape — this
    factory returns only request/response processors (IGW hosts supply
    their own backend and translator).

    Inherits ``return None`` defaults for :meth:`build_backend` and
    :meth:`build_translator` from :class:`BaseMiddlewareFactory` —
    IGW hosts supply both. The factory only contributes processors.
    """

    name: ClassVar[str] = "random_routing_igw"
    config_class: ClassVar[type[BaseModel]] = RandomRoutingConfig

    def validate(self, raw: Any) -> RandomRoutingConfig:
        """Coerce a dict / Pydantic model into ``RandomRoutingConfig``."""
        if isinstance(raw, RandomRoutingConfig):
            return raw
        if isinstance(raw, BaseModel):
            return RandomRoutingConfig(**raw.model_dump())
        if isinstance(raw, dict):
            return RandomRoutingConfig(**raw)
        raise TypeError(
            f"RandomRoutingIGWFactory.validate() expected dict or "
            f"RandomRoutingConfig, got {type(raw).__name__}"
        )

    def _stats_accumulator(self, config: RandomRoutingConfig) -> StatsAccumulator:
        """Return the shared accumulator for a build pass.

        IGW hosts own the backend so there is no ``StatsLLMBackend`` to
        share with — but the response processor still needs a stable
        accumulator to write token usage and latency into. Keyed by
        ``id(config)`` so separate build passes get independent buckets.
        """
        cache: dict[int, StatsAccumulator] = self.__dict__.setdefault(
            "_accumulator_cache", {},
        )
        return cache.setdefault(id(config), StatsAccumulator())

    def build_request_pipeline(self, config: RandomRoutingConfig) -> RequestPipeline:
        processors: list[RequestProcessor] = []
        if config.enable_stats:
            processors.append(StatsRequestProcessor())
        processors.append(RandomRoutingIGWRequestProcessor(config))
        return RequestPipeline(processors)

    def build_response_pipeline(self, config: RandomRoutingConfig) -> ResponsePipeline:
        processors: list[ResponseProcessor] = []
        if config.enable_stats:
            processors.append(StatsResponseProcessor(self._stats_accumulator(config)))
        return ResponsePipeline(processors)


register(RandomRoutingIGWFactory())
