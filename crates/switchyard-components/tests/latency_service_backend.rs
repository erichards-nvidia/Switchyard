// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use serde_json::Value;
use switchyard_components::{
    BackendSelection, EndpointHealth, EndpointHealthStatus, LatencyServiceBackendSelection,
};
use switchyard_core::{
    ChatResponseType, LlmBackend, LlmTargetId, ModelId, ProxyContext, SwitchyardError,
};

use support::config::{assert_invalid, TestResult};
use support::latency_service::{
    backend_with_targets, chat_request, streaming_target_backend, target, target_backend, Shared,
};

#[tokio::test]
async fn healthy_endpoint_serves_request_and_records_selection() -> TestResult {
    let calls = Shared::default();
    let fast = target("fast", "upstream-fast");
    let slow = target("slow", "upstream-slow");
    let backend = backend_with_targets(
        "http://latency.test",
        vec![
            target_backend(fast, "fast-backend", calls.clone(), None),
            target_backend(slow, "slow-backend", calls.clone(), None),
        ],
        0,
    )?;
    backend.update_health(
        LlmTargetId::from_static("fast"),
        EndpointHealth::with_latency(EndpointHealthStatus::Healthy, 50.0),
    )?;
    backend.update_health(
        LlmTargetId::from_static("slow"),
        EndpointHealth::with_latency(EndpointHealthStatus::Degraded, 10.0),
    )?;

    let mut ctx = ProxyContext::new();
    let response = backend.call(&mut ctx, &chat_request()).await?;

    assert_eq!(
        response
            .body()
            .and_then(|body| body.get("backend"))
            .and_then(Value::as_str),
        Some("fast-backend")
    );
    assert_eq!(ctx.selected_target, Some(LlmTargetId::from_static("fast")));
    assert_eq!(
        ctx.get::<BackendSelection>()
            .map(|selection| &selection.model),
        Some(&ModelId::from_static("upstream-fast"))
    );

    let selection = ctx
        .get::<LatencyServiceBackendSelection>()
        .ok_or_else(|| SwitchyardError::Other("selection should be recorded".to_string()))?;
    assert_eq!(selection.target_id, LlmTargetId::from_static("fast"));
    assert_eq!(selection.health.status, EndpointHealthStatus::Healthy);
    assert_eq!(selection.attempts, 1);

    let calls = calls.values()?;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].backend_name, "fast-backend");
    assert_eq!(calls[0].model.as_deref(), Some("upstream-fast"));
    assert_eq!(
        calls[0].ctx_selected_target,
        Some(LlmTargetId::from_static("fast"))
    );
    Ok(())
}

#[tokio::test]
async fn retry_avoids_failed_target_while_alternative_exists() -> TestResult {
    let calls = Shared::default();
    let failing = target("failing", "upstream-failing");
    let fallback = target("fallback", "upstream-fallback");
    let backend = backend_with_targets(
        "http://latency.test",
        vec![
            target_backend(failing, "failing-backend", calls.clone(), Some("down")),
            target_backend(fallback, "fallback-backend", calls.clone(), None),
        ],
        1,
    )?;
    backend.update_health(
        LlmTargetId::from_static("failing"),
        EndpointHealth::new(EndpointHealthStatus::Healthy),
    )?;
    backend.update_health(
        LlmTargetId::from_static("fallback"),
        EndpointHealth::new(EndpointHealthStatus::Degraded),
    )?;

    let mut ctx = ProxyContext::new();
    let response = backend.call(&mut ctx, &chat_request()).await?;

    assert_eq!(
        response
            .body()
            .and_then(|body| body.get("backend"))
            .and_then(Value::as_str),
        Some("fallback-backend")
    );
    let selection = ctx
        .get::<LatencyServiceBackendSelection>()
        .ok_or_else(|| SwitchyardError::Other("selection should be recorded".to_string()))?;
    assert_eq!(selection.target_id, LlmTargetId::from_static("fallback"));
    assert_eq!(selection.attempts, 2);

    let calls = calls.values()?;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].backend_name, "failing-backend");
    assert_eq!(calls[1].backend_name, "fallback-backend");
    Ok(())
}

#[tokio::test]
async fn exhausted_retries_return_last_target_error() -> TestResult {
    let calls = Shared::default();
    let first = target("first", "upstream-first");
    let second = target("second", "upstream-second");
    let backend = backend_with_targets(
        "http://latency.test",
        vec![
            target_backend(first, "first-backend", calls.clone(), Some("first down")),
            target_backend(second, "second-backend", calls.clone(), Some("second down")),
        ],
        1,
    )?;
    backend.update_health(
        LlmTargetId::from_static("first"),
        EndpointHealth::new(EndpointHealthStatus::Healthy),
    )?;
    backend.update_health(
        LlmTargetId::from_static("second"),
        EndpointHealth::new(EndpointHealthStatus::Degraded),
    )?;

    let mut ctx = ProxyContext::new();
    let error = match backend.call(&mut ctx, &chat_request()).await {
        Ok(_) => {
            return Err(SwitchyardError::Other(
                "all failing targets should return an error".to_string(),
            )
            .into())
        }
        Err(error) => error,
    };

    assert!(
        error.to_string().contains("second down"),
        "last target error should be returned, got {error:?}"
    );
    let calls = calls.values()?;
    assert_eq!(calls.len(), 2);
    Ok(())
}

#[tokio::test]
async fn streaming_response_is_passed_through_from_selected_target() -> TestResult {
    let calls = Shared::default();
    let backend = backend_with_targets(
        "http://latency.test",
        vec![streaming_target_backend(
            target("fast", "upstream-fast"),
            "fast-backend",
            calls.clone(),
        )],
        0,
    )?;
    backend.update_health(
        LlmTargetId::from_static("fast"),
        EndpointHealth::new(EndpointHealthStatus::Healthy),
    )?;

    let mut ctx = ProxyContext::new();
    let response = backend.call(&mut ctx, &chat_request()).await?;

    assert_eq!(response.response_type(), ChatResponseType::OpenAiStream);
    let calls = calls.values()?;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].backend_name, "fast-backend");
    Ok(())
}

#[test]
fn unknown_target_health_update_is_rejected() -> TestResult {
    let calls = Shared::default();
    let backend = backend_with_targets(
        "http://latency.test",
        vec![target_backend(
            target("known", "upstream-known"),
            "known",
            calls,
            None,
        )],
        0,
    )?;

    assert_invalid(
        backend.update_health(
            LlmTargetId::from_static("missing"),
            EndpointHealth::new(EndpointHealthStatus::Healthy),
        ),
        "unknown target health update should fail",
        "target missing is not configured",
    )
}
