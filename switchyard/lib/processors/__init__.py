# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Concrete :class:`RequestProcessor` / :class:`ResponseProcessor` implementations."""

from typing import Any

from switchyard.lib.processors.stats_request_processor import (
    STATS_STARTED_AT_KEY,
    StatsRequestProcessor,
)
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.processors.stats_response_processor_live_collector import (
    StatsResponseProcessor as StatsResponseProcessorLiveCollector,
)

__all__ = [
    "IntakeClient",
    "IntakePayloadBuilder",
    "IntakeRequestProcessor",
    "IntakeResponseProcessor",
    "STATS_STARTED_AT_KEY",
    "StatsRequestProcessor",
    "StatsResponseProcessor",
    "StatsResponseProcessorLiveCollector",
]


def __getattr__(name: str) -> Any:
    """Lazy load intake processors to avoid circular imports."""
    if name == "IntakeClient":
        from switchyard.lib.processors.intake_client import IntakeClient
        return IntakeClient
    elif name == "IntakePayloadBuilder":
        from switchyard.lib.processors.intake_payload_builder import (
            IntakePayloadBuilder,
        )
        return IntakePayloadBuilder
    elif name == "IntakeRequestProcessor":
        from switchyard.lib.processors.intake_request_processor import (
            IntakeRequestProcessor,
        )
        return IntakeRequestProcessor
    elif name == "IntakeResponseProcessor":
        from switchyard.lib.processors.intake_response_processor import (
            IntakeResponseProcessor,
        )
        return IntakeResponseProcessor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
