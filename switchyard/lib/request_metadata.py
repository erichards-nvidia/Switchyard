# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""request metadata helpers for HTTP endpoint context."""

from __future__ import annotations

from typing import Any

from switchyard_rust.components import IntakeRequestMetadata, RequestMetadata

CTX_REQUEST_METADATA = "_request_metadata"

# Existing Switchyard session header. Do not add aliases here unless a
# concrete client requires one; keeping one spelling avoids ambiguity.
PROXY_SESSION_ID_HEADER = "proxy_x_session_id"
INTAKE_ENABLED_HEADER = "x-switchyard-intake-enabled"
INTAKE_APP_HEADER = "x-switchyard-intake-app"
INTAKE_TASK_HEADER = "x-switchyard-intake-task"


def attach_request_metadata(ctx: Any, metadata: RequestMetadata) -> None:
    """Attach request metadata to both Python and Rust-owned context storage."""
    ctx.metadata[CTX_REQUEST_METADATA] = metadata
    metadata.apply_to_context(ctx)


__all__ = [
    "CTX_REQUEST_METADATA",
    "INTAKE_APP_HEADER",
    "INTAKE_ENABLED_HEADER",
    "INTAKE_TASK_HEADER",
    "PROXY_SESSION_ID_HEADER",
    "IntakeRequestMetadata",
    "RequestMetadata",
    "attach_request_metadata",
]
