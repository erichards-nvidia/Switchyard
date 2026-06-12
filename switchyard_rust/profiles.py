# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Components-v2 profile config, runtime, and typed per-profile bindings.

Exposes two surfaces that mirror the Rust trait split:

* the erased serving API (``ProfileConfigDocument``, ``ProfileConfigPlan``,
  ``Profile``) for loading config files and running any profile through
  ``run``; and
* typed per-profile classes (``<Name>ProfileConfig`` / ``<Name>Profile`` /
  ``<Name>ProcessedRequest``) that drive the full
  ``build``/``run``/``process``/``rprocess`` lifecycle and read profile-owned
  state such as a routing ``decision`` or ``selected`` target dictionary.

In both surfaces the processed-request value stays strongly typed and
profile-owned; Python never receives a generic metadata dictionary in its place.
Names are resolved lazily from the native extension on first access.
"""

from switchyard_rust.core import _load_native

_PROFILE_EXPORTS = (
    # Erased serving surface.
    "ProfileConfigDocument",
    "ProfileConfigPlan",
    "Profile",
    "load_profile_config",
    "parse_profile_config_path",
    "parse_profile_config_str",
    "ProfileInput",
    "ProfileRequestMetadata",
    # Typed per-profile config / runtime / processed-request trios.
    "PassthroughProfileConfig",
    "PassthroughProfile",
    "PassthroughProcessedRequest",
    "RandomRoutingProfileConfig",
    "RandomRoutingProfile",
    "RandomRoutingProcessedRequest",
    "LatencyServiceProfileConfig",
    "LatencyServiceProfile",
    "LatencyServiceProcessedRequest",
    "NoopProfileConfig",
    "NoopProfile",
    "NoopProcessedRequest",
)
__all__ = _PROFILE_EXPORTS


def __getattr__(name: str) -> object:
    if name in _PROFILE_EXPORTS:
        return getattr(_load_native(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
