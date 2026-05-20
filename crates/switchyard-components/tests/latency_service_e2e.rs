// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

use serde_json::{json, Value};
use switchyard_components::{
    BackendSelection, LatencyServiceBackend, LatencyServiceBackendConfig,
    LatencyServiceBackendSelection, LlmTargetBackend, OpenAiNativeBackend,
};
use switchyard_core::{
    ChatRequest, LlmBackend, LlmTargetId, ModelId, ProxyContext, SwitchyardError,
};

use support::config::{openai_target, TestResult};

#[tokio::test]
async fn mocked_latency_service_routes_real_openai_calls_to_expected_endpoint() -> TestResult {
    let server = MockServerProcess::spawn()?;
    let fast = openai_target(
        "fast",
        "upstream-fast",
        &format!("{}/fast/v1", server.base_url),
    )?;
    let slow = openai_target(
        "slow",
        "upstream-slow",
        &format!("{}/slow/v1", server.base_url),
    )?;
    let backend = LatencyServiceBackend::new(
        LatencyServiceBackendConfig::new(
            server.base_url.clone(),
            [fast.id.clone(), slow.id.clone()],
        ),
        [
            LlmTargetBackend::new(fast.clone(), Arc::new(OpenAiNativeBackend::new(fast)?)),
            LlmTargetBackend::new(slow.clone(), Arc::new(OpenAiNativeBackend::new(slow)?)),
        ],
    )?;

    backend.poll_once().await?;

    let mut ctx = ProxyContext::new();
    let response = backend
        .call(
            &mut ctx,
            &ChatRequest::openai_chat(json!({
                "model": "client-request-model",
                "messages": [{"role": "user", "content": "route me"}],
                "max_tokens": 8
            })),
        )
        .await?;
    let body = response
        .body()
        .ok_or_else(|| SwitchyardError::Other("mock response should be buffered".to_string()))?;

    assert_eq!(
        body.get("mock_endpoint").and_then(Value::as_str),
        Some("fast")
    );
    assert_eq!(
        body.get("model").and_then(Value::as_str),
        Some("upstream-fast")
    );
    assert_eq!(ctx.selected_target, Some(LlmTargetId::from_static("fast")));
    assert_eq!(
        ctx.get::<BackendSelection>()
            .map(|selection| &selection.model),
        Some(&ModelId::from_static("upstream-fast"))
    );

    let selection = ctx.get::<LatencyServiceBackendSelection>().ok_or_else(|| {
        SwitchyardError::Other("latency backend selection should be recorded".to_string())
    })?;
    assert_eq!(selection.target_id, LlmTargetId::from_static("fast"));

    let counts = reqwest::get(format!("{}/__requests", server.base_url))
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;
    assert_eq!(counts.get("health").and_then(Value::as_u64), Some(1));
    assert_eq!(counts.get("fast").and_then(Value::as_u64), Some(1));
    assert_eq!(counts.get("slow").and_then(Value::as_u64), Some(0));
    Ok(())
}

struct MockServerProcess {
    // Child process keeps the mock server isolated from the Tokio runtime used
    // by the backend under test.
    child: Child,
    base_url: String,
}

impl MockServerProcess {
    fn spawn() -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let mut child = Command::new(env!("CARGO_BIN_EXE_switchyard_latency_mock_server"))
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| SwitchyardError::Other("mock server stdout missing".to_string()))?;
        let mut reader = BufReader::new(stdout);
        let mut ready = String::new();
        // The fixture prints one readiness line after binding an ephemeral port.
        let bytes = reader.read_line(&mut ready)?;
        if bytes == 0 {
            let _ = child.kill();
            let _ = child.wait();
            return Err(SwitchyardError::Other(
                "mock server exited before printing readiness".to_string(),
            )
            .into());
        }

        let Some(base_url) = ready.trim().strip_prefix("READY ") else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(SwitchyardError::Other(format!(
                "mock server printed unexpected readiness line: {ready:?}"
            ))
            .into());
        };

        Ok(Self {
            child,
            base_url: base_url.to_string(),
        })
    }
}

impl Drop for MockServerProcess {
    fn drop(&mut self) {
        // Ensure failed assertions do not leave the fixture process running.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
