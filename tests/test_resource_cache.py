# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :class:`ResourceCache`."""

from __future__ import annotations

import asyncio

import pytest

from switchyard.lib.resource_cache import ResourceCache


async def test_two_acquires_share_one_factory_call() -> None:
    cache = ResourceCache()
    calls = 0

    async def factory() -> str:
        nonlocal calls
        calls += 1
        return "value"

    a = await cache.acquire("k", factory)
    b = await cache.acquire("k", factory)

    assert a is b == "value"
    assert calls == 1
    assert cache.refcount("k") == 2


async def test_release_decrements_and_runs_shutdown_at_zero() -> None:
    cache = ResourceCache()
    shutdowns = 0

    async def factory() -> str:
        return "v"

    async def shutdown(value: str) -> None:
        nonlocal shutdowns
        assert value == "v"
        shutdowns += 1

    await cache.acquire("k", factory)
    await cache.acquire("k", factory)
    assert cache.refcount("k") == 2

    await cache.release("k", shutdown)
    assert shutdowns == 0
    assert cache.refcount("k") == 1

    await cache.release("k", shutdown)
    assert shutdowns == 1
    assert cache.refcount("k") == 0


async def test_concurrent_acquire_runs_factory_once() -> None:
    cache = ResourceCache()
    calls = 0
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def factory() -> str:
        nonlocal calls
        calls += 1
        started.set()
        await proceed.wait()
        return "value"

    async def acquire_one() -> str:
        return await cache.acquire("k", factory)

    tasks = [asyncio.create_task(acquire_one()) for _ in range(8)]
    await started.wait()
    proceed.set()
    results = await asyncio.gather(*tasks)

    assert calls == 1
    assert all(r == "value" for r in results)
    assert cache.refcount("k") == 8


async def test_release_unknown_key_raises() -> None:
    cache = ResourceCache()

    async def shutdown(_: object) -> None:
        pass  # pragma: no cover - should not be reached

    with pytest.raises(KeyError):
        await cache.release("nope", shutdown)


async def test_re_acquire_after_full_release_calls_factory_again() -> None:
    cache = ResourceCache()
    calls = 0

    async def factory() -> int:
        nonlocal calls
        calls += 1
        return calls

    async def shutdown(_: int) -> None:
        pass

    a = await cache.acquire("k", factory)
    await cache.release("k", shutdown)
    assert cache.refcount("k") == 0

    b = await cache.acquire("k", factory)
    assert (a, b) == (1, 2)
    assert calls == 2


async def test_shutdown_exception_still_evicts_entry() -> None:
    cache = ResourceCache()

    async def factory() -> str:
        return "v"

    async def shutdown(_: str) -> None:
        raise RuntimeError("boom")

    await cache.acquire("k", factory)
    # Eviction must succeed even when shutdown raises — otherwise a
    # misbehaving shutdown leaks the entry forever.
    await cache.release("k", shutdown)
    assert cache.refcount("k") == 0


async def test_independent_keys_dont_share() -> None:
    cache = ResourceCache()
    factory_calls: dict[str, int] = {"a": 0, "b": 0}

    def make_factory(name: str):
        async def factory() -> str:
            factory_calls[name] += 1
            return name
        return factory

    a = await cache.acquire("a", make_factory("a"))
    b = await cache.acquire("b", make_factory("b"))

    assert a == "a"
    assert b == "b"
    assert factory_calls == {"a": 1, "b": 1}
    assert cache.refcount("a") == 1
    assert cache.refcount("b") == 1
