"""One-shot startup probe for `/v1/messages` support on a backend.

Used by ``launch_claude`` to decide whether to route Claude Code
traffic as a native Anthropic passthrough (when the upstream accepts
``POST /v1/messages``) or translate through OpenAI Chat Completions
(the fallback for OpenAI-only backends).

Strategy: send a POST with an empty body and real auth. The server's
response distinguishes "route not wired" (404) from "route wired, body
rejected" (400/422). Empty body is cheap and consumes no tokens.
"""

from __future__ import annotations

import logging

import httpx

log = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 3.0


def strip_v1_suffix(base_url: str) -> str:
    """Return *base_url* with a trailing ``/v1`` path component removed.

    Switchyard's ``--base-url`` convention follows OpenAI's (e.g.
    ``https://inference-api.nvidia.com/v1``), but the Anthropic SDK and
    raw ``/v1/messages`` probing both treat the base URL as the API
    root and append ``/v1/messages`` themselves. Without this trim the
    two conventions collide — ``https://host/v1`` + ``/v1/messages``
    becomes ``https://host/v1/v1/messages``.
    """
    stripped = base_url.rstrip("/")
    if stripped.endswith("/v1"):
        return stripped[:-3]
    return stripped


async def probe_anthropic_messages_support(
    *,
    base_url: str,
    api_key: str,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> bool:
    """Return True iff ``{base_url}/v1/messages`` is a functional route.

    Sends an empty-body probe POST with real auth. Response interpretation:

    * 404 → route not wired → return False (use translation)
    * 401 → auth failed (bad ``api_key``) → return False + warn (user
      issue, but we can still fall back to translation with the same
      key — the OpenAI path doesn't use this header format, so the
      translation fallback may succeed for the real traffic)
    * 400 / 422 → server validator ran → route exists → return True
    * 200 → server accepted even empty body → route exists → return True
    * 5xx / timeout / network error → server or network issue → return
      False + warn (safer to fall back to translation than to commit
      claude traffic to a broken native path)
    """
    url = f"{strip_v1_suffix(base_url)}/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(url, headers=headers, json={})
    except (httpx.TimeoutException, httpx.NetworkError) as e:
        log.warning(
            "Anthropic /v1/messages probe failed (%s); "
            "falling back to translation mode.",
            type(e).__name__,
        )
        return False

    status = resp.status_code
    if status == 404:
        return False
    if status == 401:
        log.warning(
            "Anthropic /v1/messages probe got HTTP 401 — check --api-key. "
            "Falling back to translation mode.",
        )
        return False
    if 200 <= status < 500:
        return True
    log.warning(
        "Anthropic /v1/messages probe got HTTP %d; "
        "falling back to translation mode.",
        status,
    )
    return False
