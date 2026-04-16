"""Tests for `duration_ms` in streaming data logging trace entries.

Covers both paths that hit `_log_streaming_response(..., duration_ms=...)`:
- Streaming: `StreamingResponseWrapper` measures start→end with `time.monotonic()`
- Non-streaming: explicit `duration_ms=0.0` (the endpoint doesn't track wall time)
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import pytest

from nemo_switchyard.config.streaming_data_logging import (
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.strategy.streaming_data_logging import (
    NemoSwitchyardStreamingDataLoggingStrategy,
)


def _collect(log_dir: Path) -> list[dict]:
    entries = []
    for p in sorted(log_dir.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            entries.append(json.load(f))
    return entries


def _chunk(content: str | None = None, usage: dict | None = None) -> dict:
    """Build an OpenAI-style streaming chunk."""
    delta = {"content": content} if content is not None else {}
    chunk: dict = {"choices": [{"delta": delta, "finish_reason": None}]}
    if usage is not None:
        chunk["usage"] = usage
    return chunk


class _FakeStream:
    """Minimal async iterator that yields pre-built chunks."""

    def __init__(self, chunks, sleep_s: float = 0.0):
        self._chunks = list(chunks)
        self._sleep = sleep_s

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        if self._sleep:
            await asyncio.sleep(self._sleep)
        return self._chunks.pop(0)


@pytest.fixture
def log_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def ctx():
    return ProxyContext(
        metadata={
            "original_request": {
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "hi"}],
            }
        }
    )


@pytest.mark.asyncio
async def test_streaming_entry_includes_positive_duration_ms(log_dir, ctx):
    """A wrapped stream records a duration_ms > 0 after iteration completes."""
    config = NemoSwitchyardStreamingDataLoggingStrategyConfig(log_dir=str(log_dir))
    strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

    stream = _FakeStream(
        [
            _chunk(content="Hel"),
            _chunk(content="lo"),
            _chunk(usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}),
        ],
        sleep_s=0.01,  # ensure non-zero wall time
    )

    wrapped = await strategy.aprocess(ctx, stream)
    async for _ in wrapped:
        pass
    strategy.flush()

    entries = _collect(log_dir)
    assert len(entries) == 1
    assert "duration_ms" in entries[0]
    assert entries[0]["duration_ms"] > 0
    strategy.shutdown()


@pytest.mark.asyncio
async def test_non_streaming_entry_has_zero_duration_ms(log_dir, ctx):
    """Non-streaming dict responses log duration_ms=0.0 (no timer was started)."""
    config = NemoSwitchyardStreamingDataLoggingStrategyConfig(log_dir=str(log_dir))
    strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

    response = {
        "choices": [{"message": {"role": "assistant", "content": "hi", "tool_calls": None}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    await strategy.aprocess(ctx, response)
    strategy.flush()

    entries = _collect(log_dir)
    assert len(entries) == 1
    assert entries[0]["duration_ms"] == 0.0
    strategy.shutdown()


@pytest.mark.asyncio
async def test_streaming_duration_is_rounded_to_one_decimal(log_dir, ctx):
    """Duration is stored rounded to 1 decimal place."""
    config = NemoSwitchyardStreamingDataLoggingStrategyConfig(log_dir=str(log_dir))
    strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

    stream = _FakeStream([_chunk(content="x")])
    wrapped = await strategy.aprocess(ctx, stream)
    async for _ in wrapped:
        pass
    strategy.flush()

    entries = _collect(log_dir)
    d = entries[0]["duration_ms"]
    assert isinstance(d, float)
    # round(x, 1) always has at most one fractional digit
    assert d == round(d, 1)
    strategy.shutdown()


@pytest.mark.asyncio
async def test_streaming_duration_ms_in_pair_processor(log_dir, ctx):
    """duration_ms is attached to the entry regardless of processor_type."""
    config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
        log_dir=str(log_dir),
        processor_type="pair",
        provider_id="openai",
        agent="test",
    )
    strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

    stream = _FakeStream([_chunk(content="ok"), _chunk(content="!")], sleep_s=0.005)
    wrapped = await strategy.aprocess(ctx, stream)
    async for _ in wrapped:
        pass
    strategy.flush()

    entries = _collect(log_dir)
    assert len(entries) == 1
    assert "duration_ms" in entries[0]
    assert entries[0]["duration_ms"] > 0
    strategy.shutdown()
