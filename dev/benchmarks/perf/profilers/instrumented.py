# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Instrumented wrappers around the four V2 role ABCs.

Each wrapper delegates a single async method call to an inner real
implementation while recording the elapsed wall-clock time in
milliseconds.  The wrappers are transparent to the V2 chain — they
implement the same role ABC and return identical values — so they can
be slotted into any position in a ``SwitchyardV2(...)`` without
changing behaviour.

The profiling code lives entirely in this package; nothing under
``nemo_switchyard/foundation/`` is touched.  To run without profiling,
simply assemble the chain with the real implementations directly (as
the production recipes do) — the wrappers are opt-in at chain
construction time.
"""

from __future__ import annotations

import time
from typing import Generic, TypeVar

from switchyard.lib.chat_request.base import ChatRequest, ChatRequestType
from switchyard.lib.chat_response.base import ChatResponse
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
    TranslatedResponse,
)

_T = TypeVar("_T")


class _TimingRecorder(Generic[_T]):
    """Shared timing-state holder used by every instrumented wrapper.

    Kept as a composition target (not a base class) so each wrapper can
    inherit from its V2 role ABC cleanly.  Storing the name + timings
    on a helper instance also makes it trivial for the runner to treat
    any wrapper uniformly via its ``.recorder`` attribute.
    """

    __slots__ = ("inner", "name", "timings")

    def __init__(self, inner: _T, name: str) -> None:
        self.inner = inner
        self.name = name
        self.timings: list[float] = []

    def record(self, elapsed_ms: float) -> None:
        self.timings.append(elapsed_ms)

    def reset(self) -> None:
        self.timings.clear()

    def latest(self) -> float:
        return self.timings[-1] if self.timings else 0.0

    def average(self) -> float:
        if not self.timings:
            return 0.0
        return sum(self.timings) / len(self.timings)


class InstrumentedRequestProcessor(RequestProcessor):
    """Times a wrapped :class:`RequestProcessor`'s ``process`` call."""

    def __init__(self, inner: RequestProcessor, name: str) -> None:
        self.recorder: _TimingRecorder[RequestProcessor] = _TimingRecorder(inner, name)

    @property
    def name(self) -> str:
        return self.recorder.name

    @property
    def timings(self) -> list[float]:
        return self.recorder.timings

    def reset_timings(self) -> None:
        self.recorder.reset()

    def get_latest_timing(self) -> float:
        return self.recorder.latest()

    def get_average_timing(self) -> float:
        return self.recorder.average()

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        t0 = time.perf_counter()
        result = await self.recorder.inner.process(ctx, request)
        self.recorder.record((time.perf_counter() - t0) * 1000)
        return result


class InstrumentedLLMBackend(LLMBackend):
    """Times a wrapped :class:`LLMBackend`'s ``call`` method.

    ``call`` captures only the time until ``LLMBackend`` returns a
    :class:`ChatResponse` wrapper — for streaming backends the actual
    token-level work happens later when the chain consumes the stream.
    The runner installs a separate tap on the response stream to
    capture end-to-end streaming timing.
    """

    def __init__(self, inner: LLMBackend, name: str) -> None:
        self.recorder: _TimingRecorder[LLMBackend] = _TimingRecorder(inner, name)

    @property
    def name(self) -> str:
        return self.recorder.name

    @property
    def timings(self) -> list[float]:
        return self.recorder.timings

    def reset_timings(self) -> None:
        self.recorder.reset()

    def get_latest_timing(self) -> float:
        return self.recorder.latest()

    def get_average_timing(self) -> float:
        return self.recorder.average()

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return self.recorder.inner.supported_request_types

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        t0 = time.perf_counter()
        result = await self.recorder.inner.call(ctx, request)
        self.recorder.record((time.perf_counter() - t0) * 1000)
        return result


class InstrumentedResponseProcessor(ResponseProcessor):
    """Times a wrapped :class:`ResponseProcessor`'s ``process`` call."""

    def __init__(self, inner: ResponseProcessor, name: str) -> None:
        self.recorder: _TimingRecorder[ResponseProcessor] = _TimingRecorder(inner, name)

    @property
    def name(self) -> str:
        return self.recorder.name

    @property
    def timings(self) -> list[float]:
        return self.recorder.timings

    def reset_timings(self) -> None:
        self.recorder.reset()

    def get_latest_timing(self) -> float:
        return self.recorder.latest()

    def get_average_timing(self) -> float:
        return self.recorder.average()

    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        t0 = time.perf_counter()
        result = await self.recorder.inner.process(ctx, response)
        self.recorder.record((time.perf_counter() - t0) * 1000)
        return result


class InstrumentedResponseTranslator(ResponseTranslator):
    """Times a wrapped :class:`ResponseTranslator`'s ``translate`` call.

    Note that for streaming responses this captures only the time to
    set up the translated stream, not the time to drain it — the
    translator returns an async iterable that is consumed later.
    """

    def __init__(self, inner: ResponseTranslator, name: str) -> None:
        self.recorder: _TimingRecorder[ResponseTranslator] = _TimingRecorder(inner, name)

    @property
    def name(self) -> str:
        return self.recorder.name

    @property
    def timings(self) -> list[float]:
        return self.recorder.timings

    def reset_timings(self) -> None:
        self.recorder.reset()

    def get_latest_timing(self) -> float:
        return self.recorder.latest()

    def get_average_timing(self) -> float:
        return self.recorder.average()

    async def translate(
        self,
        ctx: ProxyContext,
        request: ChatRequest,
        response: ChatResponse,
    ) -> TranslatedResponse:
        t0 = time.perf_counter()
        result = await self.recorder.inner.translate(ctx, request, response)
        self.recorder.record((time.perf_counter() - t0) * 1000)
        return result


#: Union alias for anything the runner may want to iterate uniformly to
#: reset / read per-component timings.  Matches the shape used by
#: ``PerfRunner._build_instrumented_chain`` — a flat list of every
#: instrumented wrapper in execution order.
AnyInstrumented = (
    InstrumentedRequestProcessor
    | InstrumentedLLMBackend
    | InstrumentedResponseProcessor
    | InstrumentedResponseTranslator
)
