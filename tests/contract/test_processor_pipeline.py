# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RequestProcessor protocol + RequestPipeline runtime contract.

Platform extends ``RequestProcessor`` to insert ``PathUpdateProcessor`` into
the request pipeline of any ``translate`` VM (see Platform's
``_processors.py`` and ``_factory.py``). The pipeline runner then iterates
the processor list and awaits each ``.process(ctx, request)``.

This suite locks in:
  * ``RequestProcessor`` is subclassable with an async ``.process(ctx, request)``
  * ``RequestPipeline`` accepts a list of processors and exposes the iteration
    surface Platform relies on for inspection / replacement
"""

from __future__ import annotations

from typing import Any

import pytest

from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.roles import RequestProcessor


class _CapturingRequestProcessor(RequestProcessor):
    """Minimal RequestProcessor subclass mirroring how Platform extends the protocol."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    async def process(self, ctx: ProxyContext, request: Any) -> Any:  # type: ignore[override]
        self.calls.append((ctx, request))
        return request


@pytest.mark.asyncio
async def test_request_processor_subclass_is_callable() -> None:
    """Platform subclasses ``RequestProcessor`` and overrides async ``process``.

    If the role becomes non-async, requires extra abstract methods, or changes
    the signature, this fails before Platform's `PathUpdateProcessor` would
    break at import.
    """
    proc = _CapturingRequestProcessor()
    ctx = ProxyContext()
    request: dict = {"model": "test"}
    result = await proc.process(ctx, request)
    assert result is request, "RequestProcessor.process should default to identity in this stub"
    assert proc.calls == [(ctx, request)]


def test_request_pipeline_accepts_processor_list() -> None:
    """Platform calls ``RequestPipeline(processors)`` with a plain ``list``.

    A change to required kwargs, a frozen-tuple requirement, or a builder-only
    API breaks Platform's ``VMFactoryInstance.__init__``.
    """
    procs: list[RequestProcessor] = [_CapturingRequestProcessor(), _CapturingRequestProcessor()]
    pipeline = RequestPipeline(procs)
    assert pipeline is not None


def test_request_pipeline_exposes_processors_for_inspection() -> None:
    """Platform reads `pipeline._processors` to rebuild a pipeline with one extra
    processor appended (translate-specific path-update injection).

    This is the only stable way today to compose with a factory-built pipeline.
    If the attribute is renamed or made truly private (e.g. removed), Platform
    needs a public composition API instead.
    """
    procs: list[RequestProcessor] = [_CapturingRequestProcessor()]
    pipeline = RequestPipeline(procs)
    assert hasattr(pipeline, "_processors"), (
        "RequestPipeline must expose `_processors` (or a public equivalent) so Platform "
        "can append PathUpdateProcessor to a factory-built pipeline. If you are renaming "
        "this in favor of a public composition API, surface the new name and update Platform "
        "in the same coordinated change."
    )
    assert list(pipeline._processors) == procs
