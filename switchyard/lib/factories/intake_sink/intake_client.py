# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Async HTTP client with bounded background queue for intake payloads."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from urllib.parse import quote

import httpx

from switchyard.lib.factories.intake_sink.intake_sink_config import (
    IntakeSinkConfig,
)

log = logging.getLogger(__name__)
JsonObject = dict[str, object]

#: Max seconds ``aclose()`` waits for the in-flight queue to drain before
#: bailing out and closing the HTTP client anyway.
_DRAIN_TIMEOUT_S = 30.0


class IntakeClient:
    """Fail-open queue + worker that POSTs completed turns to intake."""

    def __init__(self, config: IntakeSinkConfig) -> None:
        self._config = config
        self._queue: asyncio.Queue[JsonObject | None] = asyncio.Queue(
            maxsize=config.max_queue_size,
        )
        self._client = httpx.AsyncClient(
            headers=_auth_headers(config.api_key),
            timeout=config.request_timeout_s,
        )
        self._worker_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self._dropped = 0

    async def enqueue(self, payload: JsonObject) -> None:
        """Queue a payload for background POST."""
        await self._enqueue_payload(payload, allow_closed=False)

    def enqueue_background(self, payload_factory: Callable[[], JsonObject]) -> None:
        """Build and enqueue a payload in a client-retained background task."""
        if self._closed:
            log.warning("IntakeClient is closed; dropping payload")
            return

        task = asyncio.create_task(self._build_and_enqueue(payload_factory))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _enqueue_payload(self, payload: JsonObject, *, allow_closed: bool) -> None:
        if self._closed and not allow_closed:
            log.warning("IntakeClient is closed; dropping payload")
            return
        self._ensure_worker()
        if self._config.on_queue_full == "block":
            await self._queue.put(payload)
            return
        try:
            self._queue.put_nowait(payload)
        except asyncio.QueueFull:
            self._dropped += 1
            log.warning(
                "Intake queue full (max=%d); dropping payload. dropped=%d",
                self._config.max_queue_size,
                self._dropped,
            )

    async def _build_and_enqueue(self, payload_factory: Callable[[], JsonObject]) -> None:
        try:
            payload = payload_factory()
        except Exception:
            log.exception("Failed to build intake payload; dropping")
            return
        await self._enqueue_payload(payload, allow_closed=True)

    async def aclose(self) -> None:
        """Drain pending items, stop the worker, and close the HTTP client."""
        if self._closed:
            return
        self._closed = True
        await self._wait_for_background_tasks()
        self._ensure_worker()
        await self._queue.put(None)
        if self._worker_task is not None:
            try:
                await asyncio.wait_for(self._worker_task, timeout=_DRAIN_TIMEOUT_S)
            except asyncio.TimeoutError:
                log.warning("Timed out draining intake queue during shutdown")
                self._worker_task.cancel()
                await asyncio.gather(self._worker_task, return_exceptions=True)
        await self._client.aclose()

    async def _wait_for_background_tasks(self) -> None:
        if not self._background_tasks:
            return
        pending = list(self._background_tasks)
        try:
            await asyncio.wait_for(
                asyncio.gather(*pending, return_exceptions=True),
                timeout=_DRAIN_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            log.warning("Timed out waiting for intake background tasks during shutdown")
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    def _ensure_worker(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker())

    async def _worker(self) -> None:
        while True:
            payload = await self._queue.get()
            if payload is None:
                self._queue.task_done()
                return
            try:
                await self._post_with_retries(payload)
            finally:
                self._queue.task_done()

    async def _post_with_retries(self, payload: JsonObject) -> None:
        delay_s = 0.25
        url = self._entries_url()
        for attempt in range(self._config.max_retries + 1):
            try:
                response = await self._client.post(url, json=payload)
                if response.status_code < 400:
                    return
                if response.status_code < 500:
                    log.warning(
                        "Intake rejected payload with %d: %s",
                        response.status_code,
                        response.text[:200],
                    )
                    return
                raise httpx.HTTPStatusError(
                    "server error",
                    request=response.request,
                    response=response,
                )
            except (httpx.HTTPError, httpx.NetworkError) as exc:
                if attempt >= self._config.max_retries:
                    log.warning("Intake POST failed after retries: %s", exc)
                    return
                await asyncio.sleep(delay_s)
                delay_s *= 4

    def _entries_url(self) -> str:
        base_url = self._config.intake_base_url.rstrip("/")
        workspace = quote(self._config.workspace, safe="")
        return f"{base_url}/apis/intake/v2/workspaces/{workspace}/entries"


def _auth_headers(api_key: str | None) -> dict[str, str]:
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}
