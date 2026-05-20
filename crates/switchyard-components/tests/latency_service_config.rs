// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use std::collections::BTreeMap;

use serde_json::Value;
use switchyard_components::{
    BackendConfig, ComponentCatalog, LatencyServiceBackend, LatencyServiceBackendConfig,
    LlmTargetBackend, PipelineConfig, RouteConfig, SwitchyardConfig,
};
use switchyard_core::{BackendId, LlmTargetId, ModelId};

use support::config::{assert_invalid, target_map, TestResult};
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
fn backend_config_serializes_with_latency_service_type() -> TestResult {
    let config = BackendConfig::LatencyService(LatencyServiceBackendConfig {
        latency_service_url: "http://latency.test".to_string(),
        targets: vec![
            LlmTargetId::from_static("fast"),
            LlmTargetId::from_static("slow"),
        ],
        poll_interval_secs: 2.0,
        poll_timeout_secs: 0.5,
        max_retries: 3,
    });

    let value = serde_json::to_value(config.clone())?;
    assert_eq!(
        value.get("type").and_then(Value::as_str),
        Some("latency_service")
    );
    let decoded = serde_json::from_value::<BackendConfig>(value)?;
    assert_eq!(decoded, config);
    Ok(())
}

#[test]
fn switchyard_config_validates_latency_service_backend_references() -> TestResult {
    let fast = target("fast", "upstream-fast");
    let slow = target("slow", "upstream-slow");
    let backend_id = BackendId::from_static("latency-router");
    let valid = SwitchyardConfig {
        components: ComponentCatalog {
            targets: target_map([fast.clone(), slow.clone()]),
            ..ComponentCatalog::default()
        },
        backends: BTreeMap::from([(
            backend_id.clone(),
            BackendConfig::LatencyService(config(
                "http://latency.test",
                [fast.id.clone(), slow.id.clone()],
                2,
            )),
        )]),
        routes: BTreeMap::from([(
            ModelId::from_static("latency-profile"),
            RouteConfig::with_pipeline(backend_id.clone(), PipelineConfig::default()),
        )]),
    };

    valid.validate()?;
    let table = valid.build()?;
    assert!(table.contains(&ModelId::from_static("latency-profile")));

    let mut duplicate = valid.clone();
    duplicate.backends.insert(
        backend_id.clone(),
        BackendConfig::LatencyService(config(
            "http://latency.test",
            [fast.id.clone(), fast.id.clone()],
            2,
        )),
    );
    assert_invalid(
        duplicate.validate(),
        "duplicate targets should fail",
        "duplicate latency_service target reference fast",
    )?;

    let mut missing = valid;
    missing.backends.insert(
        backend_id,
        BackendConfig::LatencyService(config(
            "http://latency.test",
            [LlmTargetId::from_static("missing")],
            2,
        )),
    );
    assert_invalid(
        missing.validate(),
        "missing targets should fail",
        "target missing is not configured",
    )
}
