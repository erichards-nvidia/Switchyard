# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model discovery and default model selection for launcher configuration."""

from __future__ import annotations

import re
from collections.abc import Callable

import httpx


class ModelDiscoveryError(RuntimeError):
    """Raised when the upstream model catalog cannot be fetched."""


def _models_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/models"


def fetch_model_ids(
    *,
    base_url: str,
    api_key: str,
    timeout_s: float = 10.0,
) -> list[str]:
    """Fetch model ids from an OpenAI-compatible ``GET /models`` endpoint."""

    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with httpx.Client(timeout=timeout_s) as client:
            response = client.get(_models_url(base_url), headers=headers)
            response.raise_for_status()
            body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelDiscoveryError(str(exc)) from exc

    raw_items: object
    if isinstance(body, dict):
        raw_items = body.get("data", [])
    else:
        raw_items = body

    if not isinstance(raw_items, list):
        raise ModelDiscoveryError("GET /models response did not contain a model list")

    model_ids: list[str] = []
    for item in raw_items:
        if isinstance(item, str):
            model_ids.append(item)
            continue
        if not isinstance(item, dict):
            continue
        for key in ("id", "model", "name"):
            value = item.get(key)
            if isinstance(value, str) and value:
                model_ids.append(value)
                break

    return sorted(set(model_ids))


def _has_version(model_id: str, major: int, minor: int) -> bool:
    pattern = rf"(?<!\d){major}[-_.]?{minor}(?!\d)"
    return re.search(pattern, model_id) is not None


def _claude_score(model_id: str) -> int:
    lowered = model_id.lower()
    if "claude" not in lowered:
        return 0

    score = 10
    if "opus" in lowered:
        score += 80
        if _has_version(lowered, 4, 7):
            score += 100
        elif _has_version(lowered, 4, 6):
            score += 80
    elif "sonnet" in lowered:
        score += 50
    elif "haiku" in lowered:
        score += 20

    if "anthropic" in lowered:
        score += 5
    if "azure" in lowered:
        score += 3
    return score


def _gpt_score(model_id: str) -> int:
    lowered = model_id.lower()
    if "gpt" not in lowered:
        return 0

    score = 10
    version_scores = [
        ((5, 5), 120),
        ((5, 4), 110),
        ((5, 3), 100),
        ((5, 2), 90),
        ((5, 1), 80),
        ((5, 0), 70),
    ]
    matched_version = False
    for (major, minor), version_score in version_scores:
        if _has_version(lowered, major, minor):
            score += version_score
            matched_version = True
            break
    if not matched_version and re.search(r"gpt[-_]?5(?!\d)", lowered):
        score += 60

    if "openai" in lowered:
        score += 5
    if "codex" in lowered:
        score += 3
    return score


def _choose_by_score(model_ids: list[str], scorer: Callable[[str], int]) -> str | None:
    scored: list[tuple[int, str]] = []
    for model_id in model_ids:
        score = scorer(model_id)
        if score > 0:
            scored.append((score, model_id))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[0][1]


def choose_default_claude_model(model_ids: list[str]) -> str | None:
    """Pick the best Claude Code default from discovered models."""

    return _choose_by_score(model_ids, _claude_score)


def choose_default_codex_model(model_ids: list[str]) -> str | None:
    """Pick the best Codex default from discovered models."""

    return _choose_by_score(model_ids, _gpt_score)


def claude_model_candidates(model_ids: list[str]) -> list[str]:
    """Return Claude-like models, best candidates first."""

    scored: list[tuple[int, str]] = []
    for model_id in model_ids:
        score = _claude_score(model_id)
        if score > 0:
            scored.append((score, model_id))
    return [
        model_id
        for _, model_id in sorted(scored, key=lambda item: (-item[0], item[1]))
    ]


def codex_model_candidates(model_ids: list[str]) -> list[str]:
    """Return GPT-like models, best candidates first."""

    scored: list[tuple[int, str]] = []
    for model_id in model_ids:
        score = _gpt_score(model_id)
        if score > 0:
            scored.append((score, model_id))
    return [
        model_id
        for _, model_id in sorted(scored, key=lambda item: (-item[0], item[1]))
    ]
