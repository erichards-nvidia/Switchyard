# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Passthrough :class:`MiddlewareFactory`.

Single source of truth for what a "passthrough" chain contains —
processors, backend, translator — keyed off a typed
:class:`PassthroughConfig`. The factory exposes four granular
part-builders so consumers only pay for what they use:

* NMP IGW supplies its own backend and only calls
  :meth:`build_request_pipeline` / :meth:`build_response_pipeline`. The
  OpenAI SDK is never imported on this path; tier config on the config is
  inert.
* Standalone Switchyard (the recipe, the CLI, tests) calls
  :meth:`MiddlewareBundle.from_factory` which fans out to all four
  part-builders to assemble a complete chain.

Importing this module registers ``PassthroughFactory`` under the name
``"passthrough"`` in the process-wide registry. Re-imports are a no-op
(``register(replace=False)`` raises on duplicate names; the module-level
side-effect runs exactly once because Python caches module imports).
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, model_validator

from switchyard.lib.backends.llm_target import LlmTarget
from switchyard.lib.processors.stats_request_processor import (
    StatsRequestProcessor,
)
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.registry import BaseMiddlewareFactory, register
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
)
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard_rust.components import OpenAiPassthroughBackend
from switchyard_rust.translation import TranslationEngine


class PassthroughConfig(BaseModel):
    """Configuration for :class:`PassthroughFactory`.

    Builds a single OpenAI-compatible backend tier. Passthrough by
    contract means a single OpenAI-compatible upstream — native Anthropic
    upstream would be its own factory; multi-format routing is RouteLLM's
    or RandomRouting's job.

    Attributes:
        api_key/base_url/timeout: OpenAI-compatible endpoint settings.
            Passthrough intentionally does not use ``LlmTarget`` because
            the request's model should pass through unchanged.
        enable_stats: When ``True``, the factory wires a
            :class:`StatsRequestProcessor` + :class:`StatsResponseProcessor`
            pair sharing one :class:`StatsAccumulator`, **and** wraps the
            backend in :class:`StatsLlmBackend` so backend-call counters
            and ``routing_overhead_ms`` are recorded. Default ``False``
            so config-driven hosts (NMP IGW today) don't double-count
            with their own observability stack.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    api_key: str | None = None
    base_url: str | None = None
    timeout: float | None = None
    enable_stats: bool = False

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_format(cls, data: Any) -> Any:
        """Handle both legacy (api_key/base_url/timeout direct) and new (tier) formats.

        Backward compatibility: if api_key / base_url / timeout are provided
        directly on the config dict, move them into a tier subobject.
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        tier_data = data.pop("tier", data.pop("target", None))
        if isinstance(tier_data, LlmTarget):
            endpoint = tier_data.endpoint
            data.setdefault("api_key", endpoint.api_key)
            data.setdefault("base_url", endpoint.base_url)
            data.setdefault("timeout", endpoint.timeout_secs)
        elif isinstance(tier_data, dict):
            data.setdefault("api_key", tier_data.get("api_key"))
            data.setdefault("base_url", tier_data.get("base_url"))
            data.setdefault("timeout", tier_data.get("timeout", tier_data.get("timeout_secs")))
        return data


class PassthroughFactory(BaseMiddlewareFactory[PassthroughConfig]):
    """Builds a passthrough chain via granular part-builders.

    Inherits ``return None`` defaults for the optional part-builders
    from :class:`BaseMiddlewareFactory` but overrides them — passthrough
    is a full-chain factory. Pure-middleware factories (RouteLLM,
    FormatTranslate) keep the inherited ``None`` defaults.
    """

    name: ClassVar[str] = "passthrough"
    config_class: ClassVar[type[BaseModel]] = PassthroughConfig

    def validate(self, raw: Any) -> PassthroughConfig:
        """Coerce a dict (or pre-built model) into ``PassthroughConfig``."""
        if isinstance(raw, PassthroughConfig):
            return raw
        if isinstance(raw, BaseModel):
            return PassthroughConfig(**raw.model_dump())
        if isinstance(raw, dict):
            return PassthroughConfig(**raw)
        raise TypeError(
            f"PassthroughFactory.validate() expected dict or PassthroughConfig, "
            f"got {type(raw).__name__}"
        )

    # ------------------------------------------------------------------
    # Part-builders
    # ------------------------------------------------------------------

    def build_request_pipeline(self, config: PassthroughConfig) -> RequestPipeline:
        processors: list[RequestProcessor] = []
        if config.enable_stats:
            # The accumulator is shared with the response processor and
            # with ``StatsLlmBackend``; we re-derive it on each part-builder
            # via the per-call ``_stats_state`` cache below so both
            # processors see the same instance.
            processors.append(StatsRequestProcessor())
        return RequestPipeline(processors)

    def build_response_pipeline(self, config: PassthroughConfig) -> ResponsePipeline:
        processors: list[ResponseProcessor] = []
        if config.enable_stats:
            processors.append(StatsResponseProcessor(self._stats_accumulator(config)))
        return ResponsePipeline(processors)

    def build_backend(self, config: PassthroughConfig) -> LLMBackend:
        backend: LLMBackend = OpenAiPassthroughBackend(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )
        if config.enable_stats:
            from switchyard.lib.backends.stats_llm_backend import (
                StatsLlmBackend,
            )

            backend = StatsLlmBackend(backend, self._stats_accumulator(config))
        return backend

    def build_translator(self, config: PassthroughConfig) -> TranslationEngine:  # noqa: ARG002
        return TranslationEngine()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _stats_accumulator(self, config: PassthroughConfig) -> StatsAccumulator:
        """Return the stats accumulator shared by this build pass.

        The response processor and ``StatsLlmBackend`` must point at the
        *same* accumulator so token counts, latency, and backend-call
        counters land in one bucket. ``MiddlewareBundle.from_factory``
        calls the part-builders sequentially within a single build pass;
        we cache the accumulator on the factory keyed by the config
        identity so both lookups during that pass return the same
        instance. Subsequent build passes get a fresh accumulator.
        """
        cache: dict[int, StatsAccumulator] = self.__dict__.setdefault(
            "_accumulator_cache", {},
        )
        return cache.setdefault(id(config), StatsAccumulator())


register(PassthroughFactory())
