// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::stream;
use serde_json::json;
use switchyard_components::{LatencyServiceBackend, LatencyServiceBackendConfig, LlmTargetBackend};
use switchyard_core::{
    BackendFormat, ChatRequest, ChatRequestType, ChatResponse, EndpointConfig, LlmBackend,
    LlmTarget, LlmTargetId, ModelId, ProxyContext, Result, StreamEvent, SwitchyardError,
};

/// Captured backend invocation used to assert routing decisions.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservedCall {
    /// Human-readable backend fixture name.
    pub backend_name: &'static str,
    /// Model visible to the selected backend after target rewrite.
    pub model: Option<String>,
    /// Target selected on the request context before dispatch.
    pub ctx_selected_target: Option<LlmTargetId>,
    /// Request type forwarded to the backend.
    pub request_type: ChatRequestType,
}

/// Cloneable shared log for async test fixtures.
#[derive(Clone)]
pub struct Shared<T>(Arc<Mutex<Vec<T>>>);

impl<T> Default for Shared<T> {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(Vec::new())))
    }
}

impl<T: Clone> Shared<T> {
    /// Records one value in the shared fixture log.
    pub fn push(&self, value: T) -> Result<()> {
        match self.0.lock() {
            Ok(mut values) => {
                values.push(value);
                Ok(())
            }
            Err(_) => Err(SwitchyardError::Other(
                "shared test log mutex poisoned".to_string(),
            )),
        }
    }

    /// Returns a stable snapshot of all recorded values.
    pub fn values(&self) -> Result<Vec<T>> {
        match self.0.lock() {
            Ok(values) => Ok(values.clone()),
            Err(_) => Err(SwitchyardError::Other(
                "shared test log mutex poisoned".to_string(),
            )),
        }
    }
}

struct RecordingBackend {
    // This fixture mimics a concrete target backend while recording the context
    // state LatencyServiceBackend passes into MultiLlmBackend.
    name: &'static str,
    calls: Shared<ObservedCall>,
    error: Option<&'static str>,
    response_mode: ResponseMode,
}

impl RecordingBackend {
    fn new(name: &'static str, calls: Shared<ObservedCall>) -> Self {
        Self {
            name,
            calls,
            error: None,
            response_mode: ResponseMode::Completion,
        }
    }

    fn with_error(mut self, error: &'static str) -> Self {
        self.error = Some(error);
        self
    }

    fn with_response_mode(mut self, response_mode: ResponseMode) -> Self {
        self.response_mode = response_mode;
        self
    }
}

#[derive(Clone, Copy)]
enum ResponseMode {
    Completion,
    OpenAiStream,
}

static ALL_REQUEST_TYPES: [ChatRequestType; 3] = [
    ChatRequestType::OpenAiChat,
    ChatRequestType::OpenAiResponses,
    ChatRequestType::Anthropic,
];

#[async_trait]
impl LlmBackend for RecordingBackend {
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &ALL_REQUEST_TYPES
    }

    async fn call(&self, ctx: &mut ProxyContext, request: &ChatRequest) -> Result<ChatResponse> {
        // Capture before returning configured failures so retry tests can prove
        // the failed endpoint was attempted first.
        self.calls.push(ObservedCall {
            backend_name: self.name,
            model: request.model().map(str::to_string),
            ctx_selected_target: ctx.selected_target.clone(),
            request_type: request.request_type(),
        })?;

        if let Some(error) = self.error {
            return Err(SwitchyardError::Backend(error.to_string()));
        }

        match self.response_mode {
            ResponseMode::Completion => Ok(ChatResponse::openai_completion(json!({
                "backend": self.name,
                "model": request.model(),
            }))),
            ResponseMode::OpenAiStream => {
                Ok(ChatResponse::OpenAiStream(Box::pin(stream::iter([Ok(
                    StreamEvent::Json(json!({
                        "backend": self.name,
                        "model": request.model(),
                    })),
                )]))))
            }
        }
    }
}

/// Builds an OpenAI-format target fixture.
pub fn target(id: &'static str, model: &'static str) -> LlmTarget {
    LlmTarget {
        id: LlmTargetId::from_static(id),
        model: ModelId::from_static(model),
        format: BackendFormat::OpenAi,
        endpoint: EndpointConfig {
            base_url: Some(format!("https://{id}.example.test/v1")),
            api_key: Some("test-key".to_string()),
            timeout_secs: Some(5.0),
        },
        extra_body: None,
        extra_headers: BTreeMap::new(),
    }
}

/// Builds a latency-service backend config with long polling intervals for tests.
pub fn config(
    latency_service_url: &str,
    targets: impl IntoIterator<Item = LlmTargetId>,
    max_retries: usize,
) -> LatencyServiceBackendConfig {
    LatencyServiceBackendConfig {
        latency_service_url: latency_service_url.to_string(),
        targets: targets.into_iter().collect(),
        poll_interval_secs: 3600.0,
        poll_timeout_secs: 5.0,
        max_retries,
    }
}

/// Builds a latency-service backend around the provided target backends.
pub fn backend_with_targets(
    latency_service_url: &str,
    target_backends: Vec<LlmTargetBackend>,
    max_retries: usize,
) -> Result<LatencyServiceBackend> {
    let target_ids = target_backends
        .iter()
        .map(|entry| entry.target().id.clone())
        .collect::<Vec<_>>();
    LatencyServiceBackend::new(
        config(latency_service_url, target_ids, max_retries),
        target_backends,
    )
}

/// Builds a target backend fixture that can optionally fail every call.
pub fn target_backend(
    target: LlmTarget,
    name: &'static str,
    calls: Shared<ObservedCall>,
    error: Option<&'static str>,
) -> LlmTargetBackend {
    let mut backend = RecordingBackend::new(name, calls);
    if let Some(error) = error {
        backend = backend.with_error(error);
    }
    LlmTargetBackend::new(target, Arc::new(backend))
}

/// Builds a target backend fixture that returns an OpenAI stream response.
pub fn streaming_target_backend(
    target: LlmTarget,
    name: &'static str,
    calls: Shared<ObservedCall>,
) -> LlmTargetBackend {
    LlmTargetBackend::new(
        target,
        Arc::new(RecordingBackend::new(name, calls).with_response_mode(ResponseMode::OpenAiStream)),
    )
}

/// Builds the common inbound chat request used by latency backend tests.
pub fn chat_request() -> ChatRequest {
    ChatRequest::openai_chat(json!({
        "model": "incoming-model",
        "messages": [{"role": "user", "content": "hi"}],
    }))
}
