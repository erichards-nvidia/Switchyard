# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ProxyContext constants and Rust-owned context binding."""

from switchyard_rust.core import ProxyContext

# ---------------------------------------------------------------------------
# Metadata key constants
# ---------------------------------------------------------------------------
# Use these instead of bare strings to avoid silent typos and to make
# cross-component key contracts discoverable at import time.

#: Stores a deep-copy of the incoming request dict.
#: Written by RequestBufferProcessor.
CTX_ORIGINAL_REQUEST = "original_request"

#: Model that was actually used for the LLM call, after any routing/override.
#: Written by routing backends and processors.
CTX_PROXY_ACTUAL_MODEL = "_proxy_actual_model"

#: Routing metadata dict produced by RouteLLMRequestProcessor.
CTX_ROUTING = "_routing"

#: Original inbound format stored by translation layers.
CTX_ORIGINAL_FORMAT = "_original_format"

#: Original model name stored by translation layers.
CTX_ORIGINAL_MODEL = "_original_model"

#: Target wire format chosen by a router (e.g. random routing, RouteLLM).
#: Written by router RequestProcessor implementations; read by
#: FormatTranslateRequestProcessor.
CTX_TARGET_FORMAT = "_target_format"


__all__ = [
    "CTX_ORIGINAL_FORMAT",
    "CTX_ORIGINAL_MODEL",
    "CTX_ORIGINAL_REQUEST",
    "CTX_PROXY_ACTUAL_MODEL",
    "CTX_ROUTING",
    "CTX_TARGET_FORMAT",
    "ProxyContext",
]
