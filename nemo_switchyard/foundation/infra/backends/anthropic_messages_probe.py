"""One-shot startup probe for `/v1/messages` support on a backend.

Used by launchers and backend recipes to decide whether Claude-shaped
traffic can use native Anthropic Messages passthrough (when the upstream
accepts ``POST /v1/messages``) or should translate through OpenAI Chat
Completions.

Strategy: send a POST with an empty body and real auth. The server's
response distinguishes "route not wired" (404) from "route wired, body
rejected" (400/422). Empty body is cheap and consumes no tokens.
"""

from __future__ import annotations

import logging

import httpx

log = logging.getLogger(__name__)


def _interpret_status(status: int) -> bool:
    """Return True iff the status code indicates the route is wired."""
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
        "Anthropic /v1/messages probe got HTTP %d; falling back to translation mode.",
        status,
    )
    return False

_DEFAULT_TIMEOUT_S = 3.0


def _probe_headers(api_key: str) -> dict[str, str]:
    return {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }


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


def probe_anthropic_messages_support_sync(
    *,
    base_url: str,
    api_key: str,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> bool:
    """Synchronous version of :func:`probe_anthropic_messages_support`.

    Preferred at startup (no running event loop required).  Uses
    ``httpx.Client`` so no asyncio event loop is created — the async
    clients built afterward (``AsyncAnthropic``, ``AsyncOpenAI``) then
    bind their connection pools to uvicorn's event loop on first use
    rather than to a now-closed startup loop.
    """
    url = f"{strip_v1_suffix(base_url)}/v1/messages"
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(url, headers=_probe_headers(api_key), json={})
    except (httpx.TimeoutException, httpx.NetworkError) as e:
        log.warning(
            "Anthropic /v1/messages probe failed (%s); "
            "falling back to translation mode.",
            type(e).__name__,
        )
        return False
    return _interpret_status(resp.status_code)


async def probe_anthropic_messages_support(
    *,
    base_url: str,
    api_key: str,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> bool:
    """Return True iff ``{base_url}/v1/messages`` is a functional route.

    Async variant — use :func:`probe_anthropic_messages_support_sync`
    when no event loop is running.

    Sends an empty-body probe POST with real auth. Response interpretation:

    * 404 → route not wired → return False (use translation)
    * 401 → return False (the OpenAI translation fallback uses a
      different auth shape, so the real request path is still the right
      place to validate credentials)
    * 400 / 422 → server validator ran → route exists → return True
    * 200 → server accepted even empty body → route exists → return True
    * 5xx / timeout / network error → return False (safer to fall
      back to translation than to commit claude traffic to a broken
      native path)

    The probe is only an optimization for native passthrough. Failure is
    expected for OpenAI-compatible providers, so misses are debug-level
    only; the fallback path will surface real credential/network errors
    if the actual request fails.
    """
    url = f"{strip_v1_suffix(base_url)}/v1/messages"
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(url, headers=_probe_headers(api_key), json={})
    except (httpx.TimeoutException, httpx.NetworkError) as e:
        log.debug(
            "Anthropic /v1/messages probe unavailable (%s); "
            "using OpenAI translation mode.",
            type(e).__name__,
        )
        return False

    status = resp.status_code
    if status == 404:
        log.debug(
            "Anthropic /v1/messages probe got HTTP 404; "
            "using OpenAI translation mode.",
        )
        return False
    if status == 401:
        log.debug(
            "Anthropic /v1/messages probe got HTTP 401; "
            "using OpenAI translation mode.",
        )
        return False
    if 200 <= status < 500:
        return True
    log.debug(
        "Anthropic /v1/messages probe got HTTP %d; "
        "using OpenAI translation mode.",
        status,
    )
    return False
