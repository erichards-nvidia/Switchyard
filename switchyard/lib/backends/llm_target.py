# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rust-owned LLM target configuration helpers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from switchyard_rust.components import BackendFormat, EndpointConfig, LlmTarget


def coerce_llm_target(value: object, *, default_id: str) -> LlmTarget:
    """Build a Rust ``LlmTarget`` from a target object or legacy mapping."""
    if isinstance(value, LlmTarget):
        if value.id == "default" and default_id != "default":
            return LlmTarget(
                id=default_id,
                model=value.model,
                format=value.format,
                endpoint=value.endpoint,
            )
        return value
    if isinstance(value, BaseModel):
        value = value.model_dump()
    if not isinstance(value, dict):
        raise TypeError(f"expected LlmTarget or dict, got {type(value).__name__}")

    data: dict[str, Any] = dict(value)
    target_id = str(data.pop("id", default_id))
    model = data.pop("model", None)
    if not isinstance(model, str):
        raise TypeError("LlmTarget.model must be a string")

    target_format = data.pop("format", data.pop("backend_format", BackendFormat.OPENAI))
    endpoint = data.pop("endpoint", None)
    base_url = data.pop("base_url", None)
    api_key = data.pop("api_key", None)
    timeout_secs = data.pop("timeout_secs", data.pop("timeout", None))
    data.pop("tuning", None)
    if data:
        unknown = ", ".join(sorted(data))
        raise ValueError(f"unknown LlmTarget fields: {unknown}")

    return LlmTarget(
        id=target_id,
        model=model,
        format=target_format,
        endpoint=endpoint,
        base_url=base_url,
        api_key=api_key,
        timeout_secs=timeout_secs,
    )


def llm_target_with_format(target: LlmTarget, target_format: BackendFormat) -> LlmTarget:
    """Return ``target`` with a resolved backend format."""
    return LlmTarget(
        id=target.id,
        model=target.model,
        format=target_format,
        endpoint=target.endpoint,
    )


__all__ = [
    "BackendFormat",
    "EndpointConfig",
    "LlmTarget",
    "coerce_llm_target",
    "llm_target_with_format",
]
