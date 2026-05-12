# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic router dispatch backend.

This backend executes a pre-stamped routing decision. It does not score the
request or duplicate routing rules; upstream experimental processors choose a
tier and write it to ``ProxyContext.metadata``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

from switchyard.lib.backends.backend_tier import BackendTier
from switchyard.lib.backends.multi_llm_backend import MultiLLMBackend
from switchyard.lib.roles import LLMBackend

if TYPE_CHECKING:
    from switchyard.lib.chat_request.base import ChatRequest
    from switchyard.lib.proxy_context import ProxyContext

log = logging.getLogger(__name__)

#: ``ProxyContext.metadata`` key under which the upstream processor stamps the
#: chosen tier label. Read by :meth:`DeterministicRoutingLLMBackend._pick_tier`.
CTX_DETERMINISTIC_ROUTING_TIER = "_deterministic_routing_tier"


class DeterministicRoutingLLMBackend(MultiLLMBackend):
    """Dispatch to the tier picked by the upstream router processor.

    Args:
        tiers: Mapping of tier label to ``(LLMBackend, model_name)``.
            Pass pre-built backends here when you want full control. For the
            common case, use :meth:`from_tiers` so the standard OpenAI /
            Anthropic backends get built from :class:`BackendTier` config.
        default_tier: Tier label to dispatch to when the request processor
            did not run or stamped an unrecognised label. Must be a key of
            ``tiers``.
    """

    def __init__(
        self,
        *,
        tiers: dict[str, tuple[LLMBackend, str]],
        default_tier: str,
    ) -> None:
        if not tiers:
            raise ValueError(
                "DeterministicRoutingLLMBackend requires at least one tier",
            )
        if default_tier not in tiers:
            raise ValueError(
                f"default_tier {default_tier!r} not in tiers {sorted(tiers)}",
            )
        super().__init__(tiers=tiers)
        self._default_tier = default_tier

        log.info(
            "DeterministicRoutingLLMBackend: tiers=%s default=%s",
            {label: model for label, (_, model) in tiers.items()},
            default_tier,
        )

    @classmethod
    def from_tiers(
        cls,
        *,
        tiers: Mapping[str, BackendTier],
        default_tier: str,
    ) -> DeterministicRoutingLLMBackend:
        """Build a backend from a mapping of ``label -> BackendTier``."""
        if not tiers:
            raise ValueError("from_tiers requires at least one tier")
        if default_tier not in tiers:
            raise ValueError(
                f"default_tier {default_tier!r} not in tiers {sorted(tiers)}",
            )
        built = cls.build_tiers(tiers)
        return cls(tiers=built, default_tier=default_tier)

    def _pick_tier(self, ctx: ProxyContext, request: ChatRequest) -> str:  # noqa: ARG002
        """Read the tier label stamped upstream; fall back defensively."""
        picked = ctx.metadata.get(CTX_DETERMINISTIC_ROUTING_TIER)
        if isinstance(picked, str) and picked in self._backends:
            return picked

        log.warning(
            "DeterministicRoutingLLMBackend: no valid tier on ctx "
            "(found %r); defaulting to %r.",
            picked,
            self._default_tier,
        )
        return self._default_tier


__all__ = [
    "CTX_DETERMINISTIC_ROUTING_TIER",
    "DeterministicRoutingLLMBackend",
]
