// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use serde_json::json;
use switchyard_components::{EndpointHealth, EndpointHealthStatus};
use switchyard_core::{LlmBackend, LlmTargetId, SwitchyardError};

use support::config::TestResult;
use support::latency_service::{backend_with_targets, target, target_backend, Shared};
use support::OneShotServer;

#[tokio::test]
async fn poll_once_updates_cache_and_ignores_unknown_service_ids() -> TestResult {
    let server = OneShotServer::json(
        200,
        json!({
            "endpoint_health": {
                "fast": {"status": "healthy", "last_latency_ms": 42.0},
                "unknown-service-id": {"status": "degraded", "last_latency_ms": 999.0}
            }
        }),
    )?;
    let calls = Shared::default();
    let backend = backend_with_targets(
        server.base_url(),
        vec![target_backend(
            target("fast", "upstream-fast"),
            "fast",
            calls,
            None,
        )],
        0,
    )?;

    backend.poll_once().await?;
    let captured = server.captured()?;
    assert_eq!(captured.method, "GET");
    assert!(captured.path.starts_with("/v1/endpoints/health?"));
    assert!(captured.path.contains("endpoint_ids=fast"));

    let snapshot = backend.health_snapshot();
    assert_eq!(
        snapshot.get(&LlmTargetId::from_static("fast")),
        Some(&EndpointHealth::with_latency(
            EndpointHealthStatus::Healthy,
            42.0
        ))
    );
    assert!(!snapshot.contains_key(&LlmTargetId::from_static("unknown-service-id")));
    assert!(backend.is_ready());
    Ok(())
}

#[tokio::test]
async fn poll_once_tolerates_additive_health_payload_fields() -> TestResult {
    let server = OneShotServer::json(
        200,
        json!({
            "endpoint_health": {
                "fast": {
                    "status": "healthy",
                    "last_latency_ms": 42.0,
                    "reason": "warm"
                }
            },
            "generated_at": "2026-05-19T00:00:00Z"
        }),
    )?;
    let calls = Shared::default();
    let backend = backend_with_targets(
        server.base_url(),
        vec![target_backend(
            target("fast", "upstream-fast"),
            "fast",
            calls,
            None,
        )],
        0,
    )?;

    backend.poll_once().await?;
    let _captured = server.captured()?;

    assert_eq!(
        backend
            .health_snapshot()
            .get(&LlmTargetId::from_static("fast")),
        Some(&EndpointHealth::with_latency(
            EndpointHealthStatus::Healthy,
            42.0
        ))
    );
    Ok(())
}

#[tokio::test]
async fn poll_once_ignores_unknown_invalid_service_ids() -> TestResult {
    let server = OneShotServer::json(
        200,
        json!({
            "endpoint_health": {
                "fast": {"status": "healthy", "last_latency_ms": 42.0},
                "": {"status": "degraded", "last_latency_ms": 999.0}
            }
        }),
    )?;
    let calls = Shared::default();
    let backend = backend_with_targets(
        server.base_url(),
        vec![target_backend(
            target("fast", "upstream-fast"),
            "fast",
            calls,
            None,
        )],
        0,
    )?;

    backend.poll_once().await?;
    let _captured = server.captured()?;

    let snapshot = backend.health_snapshot();
    assert_eq!(snapshot.len(), 1);
    assert_eq!(
        snapshot.get(&LlmTargetId::from_static("fast")),
        Some(&EndpointHealth::with_latency(
            EndpointHealthStatus::Healthy,
            42.0
        ))
    );
    Ok(())
}

#[tokio::test]
async fn poll_failure_resets_stale_health_to_unknown_without_marking_ready() -> TestResult {
    let server = OneShotServer::json(500, json!({"error": "down"}))?;
    let calls = Shared::default();
    let backend = backend_with_targets(
        server.base_url(),
        vec![target_backend(
            target("fast", "upstream-fast"),
            "fast",
            calls,
            None,
        )],
        0,
    )?;
    backend.update_health(
        LlmTargetId::from_static("fast"),
        EndpointHealth::with_latency(EndpointHealthStatus::Healthy, 42.0),
    )?;

    let error = match backend.poll_once().await {
        Ok(_) => {
            return Err(SwitchyardError::Other("poll should fail".to_string()).into());
        }
        Err(error) => error,
    };
    assert!(error.to_string().contains("HTTP 500"));
    let _captured = server.captured()?;

    let snapshot = backend.health_snapshot();
    assert_eq!(
        snapshot.get(&LlmTargetId::from_static("fast")),
        Some(&EndpointHealth::new(EndpointHealthStatus::Unknown))
    );
    assert!(!backend.is_ready());
    Ok(())
}

#[tokio::test]
async fn malformed_health_status_resets_to_unknown() -> TestResult {
    let server = OneShotServer::json(
        200,
        json!({
            "endpoint_health": {
                "fast": {"status": "on_fire", "last_latency_ms": 42.0}
            }
        }),
    )?;
    let calls = Shared::default();
    let backend = backend_with_targets(
        server.base_url(),
        vec![target_backend(
            target("fast", "upstream-fast"),
            "fast",
            calls,
            None,
        )],
        0,
    )?;
    backend.update_health(
        LlmTargetId::from_static("fast"),
        EndpointHealth::with_latency(EndpointHealthStatus::Healthy, 42.0),
    )?;

    let error = match backend.poll_once().await {
        Ok(_) => {
            return Err(SwitchyardError::Other("malformed status should fail".to_string()).into());
        }
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("invalid JSON"),
        "malformed status should surface as invalid response, got {error:?}"
    );
    let _captured = server.captured()?;
    assert_eq!(
        backend
            .health_snapshot()
            .get(&LlmTargetId::from_static("fast")),
        Some(&EndpointHealth::new(EndpointHealthStatus::Unknown))
    );
    Ok(())
}

#[tokio::test]
async fn startup_spawns_poller_and_shutdown_stops_it() -> TestResult {
    let server = OneShotServer::json(
        200,
        json!({
            "endpoint_health": {
                "fast": {"status": "healthy", "last_latency_ms": null}
            }
        }),
    )?;
    let calls = Shared::default();
    let backend = backend_with_targets(
        server.base_url(),
        vec![target_backend(
            target("fast", "upstream-fast"),
            "fast",
            calls,
            None,
        )],
        0,
    )?;

    backend.startup().await?;
    let captured = tokio::task::spawn_blocking(move || server.captured())
        .await
        .map_err(|error| SwitchyardError::Other(format!("capture task failed: {error}")))??;
    backend.shutdown().await?;

    assert_eq!(captured.method, "GET");
    assert!(backend.is_ready());
    assert_eq!(
        backend
            .health_snapshot()
            .get(&LlmTargetId::from_static("fast")),
        Some(&EndpointHealth::new(EndpointHealthStatus::Healthy))
    );
    Ok(())
}
