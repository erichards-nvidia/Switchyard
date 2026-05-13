# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from switchyard.lib.stats_accumulator import StatsAccumulator


async def test_snapshot_sync_matches_async_snapshot_and_includes_tier_tokens():
    stats = StatsAccumulator()
    await stats.record_success(
        model="strong/model",
        backend_latency_ms=12.0,
        tier="strong",
    )
    await stats.record_usage(
        model="strong/model",
        prompt_tokens=100,
        completion_tokens=25,
        cached_tokens=10,
        total_latency_ms=20.0,
        routing_overhead_ms=8.0,
        tier="strong",
    )
    await stats.record_success(model="weak/model", tier="weak")
    await stats.record_usage(
        model="weak/model",
        prompt_tokens=40,
        completion_tokens=5,
        tier="weak",
    )

    sync_snapshot = stats.snapshot_sync()

    assert sync_snapshot == await stats.snapshot()
    assert sync_snapshot["total_requests"] == 2
    assert sync_snapshot["total_tokens"]["prompt"] == 140
    assert sync_snapshot["total_tokens"]["completion"] == 30
    assert sync_snapshot["models"]["strong/model"]["tier"] == "strong"
    assert sync_snapshot["tiers"]["strong"]["prompt_tokens"] == 100
    assert sync_snapshot["tiers"]["strong"]["completion_tokens"] == 25
    assert sync_snapshot["tiers"]["weak"]["prompt_tokens"] == 40
    assert sync_snapshot["tiers"]["weak"]["completion_tokens"] == 5


async def test_snapshot_includes_generic_tier_rollup():
    stats = StatsAccumulator()
    await stats.record_success(model="plugin/model-a", tier="plugin")
    await stats.record_usage(
        model="plugin/model-a",
        prompt_tokens=2,
        completion_tokens=3,
        tier="plugin",
    )
    await stats.record_success(model="plugin/model-b", tier="plugin")
    await stats.record_usage(
        model="plugin/model-b",
        prompt_tokens=5,
        completion_tokens=7,
        tier="plugin",
    )

    snapshot = await stats.snapshot()

    assert snapshot["models"]["plugin/model-a"]["tier"] == "plugin"
    assert snapshot["models"]["plugin/model-b"]["tier"] == "plugin"
    assert snapshot["tiers"]["plugin"]["model"] == "plugin/model-a"
    assert snapshot["tiers"]["plugin"]["calls"] == 2
    assert snapshot["tiers"]["plugin"]["prompt_tokens"] == 7
    assert snapshot["tiers"]["plugin"]["completion_tokens"] == 10


async def test_reset_sync_clears_async_recorded_stats():
    stats = StatsAccumulator()
    await stats.record_success(model="model")
    await stats.record_usage(model="model", prompt_tokens=10, completion_tokens=5)

    stats.reset_sync()

    snapshot = await stats.snapshot()
    assert snapshot["total_requests"] == 0
    assert snapshot["total_tokens"]["total"] == 0
    assert snapshot["models"] == {}
