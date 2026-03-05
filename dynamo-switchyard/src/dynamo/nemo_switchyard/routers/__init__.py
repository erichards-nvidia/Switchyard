# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model router factory with lazy imports."""

import importlib
from typing import List, Type

from dynamo.nemo_switchyard.base import BaseModelRouter

_ROUTER_MAP = {
    "routellm": (".routellm_router", "RouteLLMRouter"),
}


def get_model_router_class(name: str) -> Type[BaseModelRouter]:
    """Lazy import and return the router class for the given name.

    Args:
        name: Router name (must be a key in _ROUTER_MAP).

    Returns:
        The router class.

    Raises:
        KeyError: If the router name is not registered.
    """
    if name not in _ROUTER_MAP:
        raise KeyError(
            f"Unknown model router {name!r}. "
            f"Available routers: {list_model_routers()}"
        )
    module_path, class_name = _ROUTER_MAP[name]
    module = importlib.import_module(module_path, package=__name__)
    return getattr(module, class_name)


def list_model_routers() -> List[str]:
    """Return sorted list of available router names."""
    return sorted(_ROUTER_MAP)
