// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use switchyard_components::{LatencyServiceBackend, LatencyServiceBackendConfig, LlmTargetBackend};
use switchyard_core::LlmTargetId;

use support::config::{assert_invalid, TestResult};
use support::latency_service::{config, target, target_backend, Shared};

#[test]
fn backend_constructor_rejects_empty_url_targets_and_bad_durations() -> TestResult {
    let calls = Shared::default();
    let target = target("fast", "upstream-fast");
    let target_id = target.id.clone();
    let target_backend = || target_backend(target.clone(), "fast", calls.clone(), None);

    assert_invalid(
        LatencyServiceBackend::new(config("", [target_id.clone()], 0), vec![target_backend()]),
        "empty latency service URL should fail",
        "requires latency_service_url",
    )?;

    assert_invalid(
        LatencyServiceBackend::new(
            config("http://latency.test", Vec::<LlmTargetId>::new(), 0),
            Vec::<LlmTargetBackend>::new(),
        ),
        "empty targets should fail",
        "requires at least one target",
    )?;

    let mut bad_interval = config("http://latency.test", [target_id.clone()], 0);
    bad_interval.poll_interval_secs = 0.0;
    assert_invalid(
        LatencyServiceBackend::new(bad_interval, vec![target_backend()]),
        "zero poll interval should fail",
        "poll_interval_secs",
    )?;

    let mut bad_timeout = config("http://latency.test", [target_id], 0);
    bad_timeout.poll_timeout_secs = f64::INFINITY;
    assert_invalid(
        LatencyServiceBackend::new(bad_timeout, vec![target_backend()]),
        "infinite poll timeout should fail",
        "poll_timeout_secs",
    )
}

#[test]
fn latency_service_config_round_trips_directly() -> TestResult {
    let config = LatencyServiceBackendConfig {
        latency_service_url: "http://latency.test".to_string(),
        targets: vec![
            LlmTargetId::from_static("fast"),
            LlmTargetId::from_static("slow"),
        ],
        poll_interval_secs: 2.0,
        poll_timeout_secs: 0.5,
        max_retries: 3,
    };

    let value = serde_json::to_value(config.clone())?;
    let decoded = serde_json::from_value::<LatencyServiceBackendConfig>(value)?;
    assert_eq!(decoded, config);
    Ok(())
}

#[test]
fn backend_constructor_rejects_duplicate_or_mismatched_targets() -> TestResult {
    let calls = Shared::default();
    let fast = target("fast", "upstream-fast");
    let slow = target("slow", "upstream-slow");

    assert_invalid(
        LatencyServiceBackend::new(
            config("http://latency.test", [fast.id.clone(), fast.id.clone()], 2),
            vec![
                target_backend(fast.clone(), "fast", calls.clone(), None),
                target_backend(slow.clone(), "slow", calls.clone(), None),
            ],
        ),
        "duplicate targets should fail",
        "duplicate target references",
    )?;

    assert_invalid(
        LatencyServiceBackend::new(
            config(
                "http://latency.test",
                [LlmTargetId::from_static("missing")],
                2,
            ),
            vec![target_backend(fast, "fast", calls, None)],
        ),
        "mismatched targets should fail",
        "configured targets do not match built target backends",
    )
}
