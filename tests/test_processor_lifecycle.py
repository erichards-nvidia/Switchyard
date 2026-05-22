# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``startup()`` / ``shutdown()`` lifecycle hooks on processors."""

from __future__ import annotations

import pytest

from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard_rust.core import ChatRequest, ChatResponse, SwitchyardProcessorError


class _StubRequestProcessor(RequestProcessor):
    """Records lifecycle events to a shared log."""

    def __init__(self, name: str, log: list[str], *, fail_startup: bool = False) -> None:
        self.name = name
        self._log = log
        self._fail_startup = fail_startup

    async def process(
        self, ctx: ProxyContext, request: ChatRequest
    ) -> ChatRequest:  # pragma: no cover - not exercised
        return request

    async def startup(self) -> None:
        if self._fail_startup:
            self._log.append(f"{self.name}:startup:fail")
            raise RuntimeError(f"{self.name} startup failed")
        self._log.append(f"{self.name}:startup")

    async def shutdown(self) -> None:
        self._log.append(f"{self.name}:shutdown")


class _StubResponseProcessor(ResponseProcessor):
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self._log = log

    async def process(
        self, ctx: ProxyContext, response: ChatResponse
    ) -> ChatResponse:  # pragma: no cover
        return response

    async def startup(self) -> None:
        self._log.append(f"{self.name}:startup")

    async def shutdown(self) -> None:
        self._log.append(f"{self.name}:shutdown")


async def test_default_lifecycle_hooks_are_no_ops() -> None:
    class Bare(RequestProcessor):
        async def process(
            self, ctx: ProxyContext, request: ChatRequest
        ) -> ChatRequest:
            return request

    p = Bare()
    await p.startup()
    await p.shutdown()


async def test_request_pipeline_runs_startup_in_order() -> None:
    log: list[str] = []
    pipeline = RequestPipeline(
        [_StubRequestProcessor("a", log), _StubRequestProcessor("b", log)]
    )

    await pipeline.startup()

    assert log == ["a:startup", "b:startup"]


async def test_request_pipeline_runs_shutdown_in_reverse_order() -> None:
    log: list[str] = []
    pipeline = RequestPipeline(
        [_StubRequestProcessor("a", log), _StubRequestProcessor("b", log)]
    )

    await pipeline.shutdown()

    assert log == ["b:shutdown", "a:shutdown"]


async def test_request_pipeline_startup_failure_tears_down_started_processors() -> None:
    log: list[str] = []
    pipeline = RequestPipeline(
        [
            _StubRequestProcessor("a", log),
            _StubRequestProcessor("b", log, fail_startup=True),
            _StubRequestProcessor("c", log),
        ]
    )

    with pytest.raises(RuntimeError, match="b startup failed"):
        await pipeline.startup()

    # ``a`` was started, ``b`` failed, ``c`` never ran. Already-started
    # processors get a ``shutdown`` in reverse order — here only ``a``.
    assert log == ["a:startup", "b:startup:fail", "a:shutdown"]


async def test_request_pipeline_shutdown_surfaces_first_error_but_continues() -> None:
    log: list[str] = []

    class Boom(RequestProcessor):
        async def process(
            self, ctx: ProxyContext, request: ChatRequest
        ) -> ChatRequest:  # pragma: no cover
            return request

        async def shutdown(self) -> None:
            log.append("boom:shutdown:fail")
            raise RuntimeError("boom")

    pipeline = RequestPipeline(
        [_StubRequestProcessor("a", log), Boom(), _StubRequestProcessor("c", log)]
    )

    # The first shutdown error is surfaced after every processor gets cleanup.
    with pytest.raises(SwitchyardProcessorError, match="boom"):
        await pipeline.shutdown()

    assert log == ["c:shutdown", "boom:shutdown:fail", "a:shutdown"]


async def test_response_pipeline_lifecycle_mirrors_request_pipeline() -> None:
    log: list[str] = []
    pipeline = ResponsePipeline(
        [_StubResponseProcessor("a", log), _StubResponseProcessor("b", log)]
    )

    await pipeline.startup()
    await pipeline.shutdown()

    assert log == ["a:startup", "b:startup", "b:shutdown", "a:shutdown"]


async def test_pipeline_lifecycle_flattens_nested_pipelines() -> None:
    log: list[str] = []
    inner = RequestPipeline(
        [_StubRequestProcessor("inner-a", log), _StubRequestProcessor("inner-b", log)]
    )
    outer = RequestPipeline([_StubRequestProcessor("outer-pre", log), inner])

    await outer.startup()
    await outer.shutdown()

    assert log == [
        "outer-pre:startup",
        "inner-a:startup",
        "inner-b:startup",
        "inner-b:shutdown",
        "inner-a:shutdown",
        "outer-pre:shutdown",
    ]
