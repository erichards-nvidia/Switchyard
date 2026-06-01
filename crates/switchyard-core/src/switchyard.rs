// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executable routing profile and its type-state builder.

use std::sync::Arc;

use crate::context::ProxyContext;
use crate::error::Result;
use crate::pipeline::{RequestPipeline, ResponsePipeline};
use crate::roles::{LlmBackend, RequestProcessor, ResponseProcessor};
use crate::types::{ChatRequest, ChatResponse};

/// Runs request processors, one backend, and response processors for each call.
#[derive(Clone)]
pub struct Profile {
    request_pipeline: RequestPipeline,
    backend: Arc<dyn LlmBackend>,
    response_pipeline: ResponsePipeline,
}

/// Compatibility alias for callers that still use the old chain name.
pub type Switchyard = Profile;

impl Profile {
    /// Starts a builder that requires a backend before it can build.
    pub fn builder() -> ProfileBuilder<MissingBackend> {
        ProfileBuilder::new()
    }

    /// Creates a chain from explicit processor lists and a backend.
    pub fn new(
        request_processors: impl IntoIterator<Item = Arc<dyn RequestProcessor>>,
        backend: Arc<dyn LlmBackend>,
        response_processors: impl IntoIterator<Item = Arc<dyn ResponseProcessor>>,
    ) -> Self {
        Self {
            request_pipeline: RequestPipeline::new(request_processors),
            backend,
            response_pipeline: ResponsePipeline::new(response_processors),
        }
    }

    /// Returns the configured request pipeline.
    pub fn request_pipeline(&self) -> &RequestPipeline {
        &self.request_pipeline
    }

    /// Returns the configured backend.
    pub fn backend(&self) -> &Arc<dyn LlmBackend> {
        &self.backend
    }

    /// Returns the configured response pipeline.
    pub fn response_pipeline(&self) -> &ResponsePipeline {
        &self.response_pipeline
    }

    /// Starts all chain components and rolls back previously-started components on failure.
    pub async fn startup(&self) -> Result<()> {
        self.request_pipeline.startup().await?;
        if let Err(error) = self.backend.startup().await {
            let _ = self.request_pipeline.shutdown().await;
            return Err(error);
        }
        if let Err(error) = self.response_pipeline.startup().await {
            let _ = self.backend.shutdown().await;
            let _ = self.request_pipeline.shutdown().await;
            return Err(error);
        }
        Ok(())
    }

    /// Shuts down response processors, backend, and request processors in reverse call order.
    pub async fn shutdown(&self) -> Result<()> {
        let response_result = self.response_pipeline.shutdown().await;
        let backend_result = self.backend.shutdown().await;
        let request_result = self.request_pipeline.shutdown().await;
        response_result.and(backend_result).and(request_result)
    }

    /// Primary execution path: runs request processors, the backend, and response processors.
    ///
    /// Returns the processed request alongside the response so FFI callers can
    /// pass the post-request-pipeline request to terminal translation without
    /// re-running processors or duplicating executor logic.
    pub async fn call_with_context_parts(
        &self,
        ctx: &mut ProxyContext,
        request: ChatRequest,
    ) -> Result<(ChatRequest, ChatResponse)> {
        let request = self.request_pipeline.process(ctx, request).await?;
        let response = self.backend.call(ctx, &request).await?;
        let response = self.response_pipeline.process(ctx, response).await?;
        Ok((request, response))
    }

    /// Compatibility wrapper for callers that only need the response.
    pub async fn call(&self, request: ChatRequest) -> Result<ChatResponse> {
        let mut ctx = ProxyContext::default();
        self.call_with_context(&mut ctx, request).await
    }

    /// Compatibility wrapper for callers that provide context but only need the response.
    pub async fn call_with_context(
        &self,
        ctx: &mut ProxyContext,
        request: ChatRequest,
    ) -> Result<ChatResponse> {
        let (_, response) = self.call_with_context_parts(ctx, request).await?;
        Ok(response)
    }
}

/// Marker used by the builder until a backend is supplied.
#[derive(Clone, Copy, Debug, Default)]
pub struct MissingBackend;

/// Compatibility alias for callers that still use the old builder name.
pub type SwitchyardBuilder<B> = ProfileBuilder<B>;

/// Type-state builder for a runnable profile chain.
pub struct ProfileBuilder<B> {
    request_processors: Vec<Arc<dyn RequestProcessor>>,
    backend: B,
    response_processors: Vec<Arc<dyn ResponseProcessor>>,
}

impl ProfileBuilder<MissingBackend> {
    // Private constructor keeps callers on the type-state builder path.
    fn new() -> Self {
        Self {
            request_processors: Vec::new(),
            backend: MissingBackend,
            response_processors: Vec::new(),
        }
    }

    /// Sets the backend and unlocks `build`.
    pub fn backend(self, backend: Arc<dyn LlmBackend>) -> ProfileBuilder<Arc<dyn LlmBackend>> {
        ProfileBuilder {
            request_processors: self.request_processors,
            backend,
            response_processors: self.response_processors,
        }
    }
}

impl<B> ProfileBuilder<B> {
    /// Appends a request processor.
    pub fn request_processor(mut self, processor: Arc<dyn RequestProcessor>) -> Self {
        self.request_processors.push(processor);
        self
    }

    /// Appends all processors from an existing request pipeline.
    pub fn request_pipeline(mut self, pipeline: RequestPipeline) -> Self {
        self.request_processors
            .extend(pipeline.processors().iter().cloned());
        self
    }

    /// Appends a response processor.
    pub fn response_processor(mut self, processor: Arc<dyn ResponseProcessor>) -> Self {
        self.response_processors.push(processor);
        self
    }

    /// Appends all processors from an existing response pipeline.
    pub fn response_pipeline(mut self, pipeline: ResponsePipeline) -> Self {
        self.response_processors
            .extend(pipeline.processors().iter().cloned());
        self
    }
}

impl ProfileBuilder<Arc<dyn LlmBackend>> {
    /// Builds the executable chain once a backend is present.
    pub fn build(self) -> Profile {
        Profile::new(
            self.request_processors,
            self.backend,
            self.response_processors,
        )
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests for the executable chain builder and call path.

    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use serde_json::json;

    use crate::context::ProxyContext;
    use crate::error::{Result, SwitchyardError};
    use crate::roles::{LlmBackend, RequestProcessor, ResponseProcessor};
    use crate::switchyard::Profile;
    use crate::types::{ChatRequest, ChatRequestType, ChatResponse};

    static OPENAI_CHAT_ONLY: [ChatRequestType; 1] = [ChatRequestType::OpenAiChat];

    #[derive(Clone)]
    struct EventLog(Arc<Mutex<Vec<&'static str>>>);

    impl EventLog {
        fn new() -> Self {
            Self(Arc::new(Mutex::new(Vec::new())))
        }

        fn push(&self, value: &'static str) {
            match self.0.lock() {
                Ok(mut values) => values.push(value),
                Err(_) => panic!("event log mutex poisoned"),
            }
        }

        fn values(&self) -> Vec<&'static str> {
            match self.0.lock() {
                Ok(values) => values.clone(),
                Err(_) => panic!("event log mutex poisoned"),
            }
        }
    }

    struct RecordingRequestProcessor {
        name: &'static str,
        log: EventLog,
    }

    #[async_trait]
    impl RequestProcessor for RecordingRequestProcessor {
        async fn process(
            &self,
            _ctx: &mut ProxyContext,
            mut request: ChatRequest,
        ) -> Result<ChatRequest> {
            self.log.push(self.name);
            request.set_model(format!("{}-model", self.name));
            Ok(request)
        }
    }

    struct RecordingBackend {
        log: EventLog,
    }

    #[async_trait]
    impl LlmBackend for RecordingBackend {
        fn supported_request_types(&self) -> &[ChatRequestType] {
            &OPENAI_CHAT_ONLY
        }

        async fn call(
            &self,
            ctx: &mut ProxyContext,
            request: &ChatRequest,
        ) -> Result<ChatResponse> {
            self.log.push("backend");
            ctx.insert(SelectedByBackend(
                request.model().unwrap_or_default().to_string(),
            ));
            Ok(ChatResponse::openai_completion(json!({
                "model": request.model(),
                "choices": [],
            })))
        }
    }

    struct RecordingResponseProcessor {
        log: EventLog,
    }

    #[async_trait]
    impl ResponseProcessor for RecordingResponseProcessor {
        async fn process(
            &self,
            _ctx: &mut ProxyContext,
            response: ChatResponse,
        ) -> Result<ChatResponse> {
            self.log.push("response");
            Ok(response)
        }
    }

    struct SelectedByBackend(String);

    // Verifies processors, backend, and response processors run in configured order.
    #[tokio::test]
    async fn switchyard_runs_chain_in_order() -> Result<()> {
        let log = EventLog::new();
        let profile = Profile::builder()
            .request_processor(Arc::new(RecordingRequestProcessor {
                name: "request_a",
                log: log.clone(),
            }))
            .request_processor(Arc::new(RecordingRequestProcessor {
                name: "request_b",
                log: log.clone(),
            }))
            .backend(Arc::new(RecordingBackend { log: log.clone() }))
            .response_processor(Arc::new(RecordingResponseProcessor { log: log.clone() }))
            .build();

        let mut ctx =
            ProxyContext::with_request_id(crate::ids::RequestId::from_static("test-request"));
        let result = profile
            .call_with_context(
                &mut ctx,
                ChatRequest::openai_chat(json!({
                    "model": "client-model",
                    "messages": [],
                })),
            )
            .await?;

        let selected = match ctx.get::<SelectedByBackend>() {
            Some(selected) => selected,
            None => panic!("backend should store selection"),
        };
        assert_eq!(selected.0, "request_b-model");
        assert_eq!(
            log.values(),
            vec!["request_a", "request_b", "backend", "response"]
        );
        match result {
            ChatResponse::OpenAiCompletion(response) => {
                assert_eq!(response.body()["model"], "request_b-model");
            }
            other => panic!("unexpected response: {other:?}"),
        }
        Ok(())
    }

    #[tokio::test]
    async fn switchyard_can_return_processed_request_with_response() -> Result<()> {
        let log = EventLog::new();
        let profile = Profile::builder()
            .request_processor(Arc::new(RecordingRequestProcessor {
                name: "translated",
                log: log.clone(),
            }))
            .backend(Arc::new(RecordingBackend { log: log.clone() }))
            .build();

        let mut ctx = ProxyContext::default();
        let (processed_request, response) = profile
            .call_with_context_parts(
                &mut ctx,
                ChatRequest::openai_chat(json!({
                    "model": "client-model",
                    "messages": [],
                })),
            )
            .await?;

        if processed_request.model() != Some("translated-model") {
            return Err(SwitchyardError::Other(format!(
                "unexpected processed model: {:?}",
                processed_request.model()
            )));
        }
        match response {
            ChatResponse::OpenAiCompletion(response) => {
                assert_eq!(response.body()["model"], "translated-model");
            }
            other => {
                return Err(SwitchyardError::Other(format!(
                    "unexpected response: {other:?}"
                )));
            }
        }
        Ok(())
    }
}
