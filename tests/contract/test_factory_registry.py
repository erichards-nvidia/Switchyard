# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Factory registry contract.

Platform's `nemo-switchyard` plugin maps user-facing ``config_type`` strings
(``random_routing``, ``translate``) to factory classes via
``switchyard.lib.registry.lookup``. If a factory is renamed, removed, or stops
auto-registering when its containing module is imported, Platform's VM
upserts start failing with ``Unknown config_type`` at runtime.

This suite locks down:
  * ``lookup(name)`` resolves the factories Platform references
  * Factory classes expose the ``MiddlewareFactory`` shape Platform calls
    against (``build_request_pipeline`` / ``build_response_pipeline``)
"""

from __future__ import annotations

import pytest

# Side-effect imports: these register their factories under the canonical names
import switchyard.lib.factories  # noqa: F401  — registers intake_sink, latency_service, random_routing
import switchyard.lib.factories.translate  # noqa: F401  — registers translate
from switchyard.lib.factories.translate import TranslateFactory
from switchyard.lib.registry import lookup

PLATFORM_FACTORY_NAMES = ["random_routing", "translate"]


@pytest.mark.parametrize("name", PLATFORM_FACTORY_NAMES)
def test_lookup_resolves(name: str) -> None:
    """Platform calls ``lookup(name)`` and expects a usable factory object back.

    The current contract is "object exposing ``build_request_pipeline`` and
    ``build_response_pipeline``" — switchyard may return a class or a
    pre-instantiated factory; Platform treats both uniformly.
    """
    factory = lookup(name)
    assert factory is not None, f"`lookup({name!r})` returned None"


def test_translate_resolves_to_the_translate_factory_surface() -> None:
    """``lookup('translate')`` must resolve to something whose type is
    ``TranslateFactory`` (or be the class itself).

    Platform does both ``lookup('translate')`` and the direct
    ``from switchyard.lib.factories.translate import TranslateFactory`` — a
    divergence here means the registry and the import surface are out of sync.
    """
    via_lookup = lookup("translate")
    assert via_lookup is TranslateFactory or isinstance(via_lookup, TranslateFactory), (
        f"`lookup('translate')` returned {via_lookup!r}, which is not the same as nor an instance of "
        f"{TranslateFactory!r}. Platform binds these two interchangeably; keep them aligned."
    )


@pytest.mark.parametrize("name", PLATFORM_FACTORY_NAMES)
def test_factory_exposes_pipeline_builders(name: str) -> None:
    """Factories must expose `build_request_pipeline` and `build_response_pipeline`.

    Platform's `VMFactoryInstance` calls both at VM-upsert time.
    """
    factory = lookup(name)
    for method in ("build_request_pipeline", "build_response_pipeline"):
        attr = getattr(factory, method, None)
        assert attr is not None and callable(attr), (
            f"Factory {factory!r} (registered as {name!r}) is missing callable `{method}`. "
            f"Platform's `_factory.py` calls this on every VM upsert."
        )
