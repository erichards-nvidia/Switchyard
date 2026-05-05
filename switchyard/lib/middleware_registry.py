# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiddlewareRegistry — route inbound requests to per-model SwitchyardV2 chains.

Stores a mapping of model name → :class:`SwitchyardV2` and an optional
fallback chain for unregistered models.  The three V2 HTTP endpoints read
``body["model"]``, call :meth:`lookup_switchyard`, and dispatch to the returned
chain.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from switchyard.lib.switchyard import SwitchyardV2

log = logging.getLogger(__name__)


class MiddlewareRegistry:
    """Registry that maps model names to pre-built :class:`SwitchyardV2` chains.

    Register one chain per model the proxy should handle explicitly and set an
    optional default chain for all other models.  Endpoint handlers use
    :meth:`lookup_switchyard` at request time.
    """

    #: Same key as :class:`SwitchyardV2` so app factories store this under the
    #: attribute the V2 endpoint handlers already read.
    state_key: ClassVar[str] = "switchyard_v2"

    def __init__(self) -> None:
        self._by_model: dict[str, SwitchyardV2] = {}
        self._default: SwitchyardV2 | None = None

    def register(self, model: str, switchyard: SwitchyardV2) -> None:
        """Register *switchyard* as the exact-match chain for *model*."""
        self._by_model[model] = switchyard
        log.debug("MiddlewareRegistry: registered chain for model=%r", model)

    def set_default(self, switchyard: SwitchyardV2) -> None:
        """Set *switchyard* as the fallback chain for unregistered models."""
        self._default = switchyard
        log.debug("MiddlewareRegistry: set default chain %r", type(switchyard).__name__)

    def lookup_switchyard(self, model: str) -> SwitchyardV2:
        """Return the chain for *model*, falling back to the default.

        Raises:
            KeyError: *model* is unregistered and no default chain was set.
        """
        chain = self._by_model.get(model)
        if chain is not None:
            log.debug("MiddlewareRegistry: model=%r → registered chain", model)
            return chain
        if self._default is not None:
            log.debug("MiddlewareRegistry: model=%r → default chain", model)
            return self._default
        raise KeyError(model)

    def get_default_switchyard(self) -> SwitchyardV2 | None:
        """Return the default chain, or ``None`` if none was set."""
        return self._default

    def iter_components(self) -> list[Any]:
        """Return all chain components across registered chains, deduplicated.

        The default chain's components appear first, followed by model-specific
        chains in registration order.  Components shared by object identity are
        returned once so endpoint/shutdown hooks are not double-registered.
        """
        seen: set[int] = set()
        result: list[Any] = []
        for switchyard in [self._default, *self._by_model.values()]:
            if switchyard is None:
                continue
            for component in switchyard.iter_components():
                if id(component) in seen:
                    continue
                seen.add(id(component))
                result.append(component)
        return result
