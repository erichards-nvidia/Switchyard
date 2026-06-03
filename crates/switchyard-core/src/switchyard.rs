// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executable routing profile and its type-state builder.

use std::sync::Arc;

use crate::context::{EvictedTargets, ProxyContext};
use crate::error::{Result, SwitchyardError};
use crate::ids::LlmTargetId;
use crate::pipeline::{RequestPipeline, ResponsePipeline};
use crate::roles::{LlmBackend, RequestProcessor, ResponseProcessor};
use crate::types::{ChatRequest, ChatResponse};

/// Runs request processors, one backend, and response processors for each call.
#[derive(Clone)]
pub struct Profile {
    request_pipeline: RequestPipeline,
    backend: Arc<dyn LlmBackend>,
    response_pipeline: ResponsePipeline,
    /// Target the chain rewrites `ctx.selected_target` to when the picker
    /// lands on a target already in `EvictedTargets`. None means the route
    /// has no fallback configured (typically single-target routes).
    fallback_target_on_evict: Option<LlmTargetId>,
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
            fallback_target_on_evict: None,
        }
    }

    /// Returns the configured fallback target, if any.
    pub fn fallback_target_on_evict(&self) -> Option<&LlmTargetId> {
        self.fallback_target_on_evict.as_ref()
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
    /// Returns the processed request alongside the response so FFI callers can pass the
    /// post-request-pipeline request to terminal translation without re-running processors.
    ///
    /// If the backend raises `ContextWindowExceeded` AND a `fallback_target_on_evict` is
    /// configured, the failing target is added to `EvictedTargets`, the pick is rewritten
    /// to the fallback, and only the backend + response stages run again — request
    /// processors run exactly once so side-effecting processors are not double-counted.
    /// A second `ContextWindowExceeded` surfaces as `ContextPoolExhausted`.
    ///
    /// With no fallback configured (single-target / passthrough routes) the retry is
    /// skipped — re-running the same target with the same request is a guaranteed-to-fail
    /// duplicate upstream round-trip, and the caller is better served by the precise
    /// original `ContextWindowExceeded` than by a synthesized `ContextPoolExhausted`.
    /// Other errors propagate unchanged.
    pub async fn call_with_context_parts(
        &self,
        ctx: &mut ProxyContext,
        request: ChatRequest,
    ) -> Result<(ChatRequest, ChatResponse)> {
        let request = self.request_pipeline.process(ctx, request).await?;
        match self.call_backend_stage(ctx, &request).await {
            Err(SwitchyardError::ContextWindowExceeded {
                target_id, message, ..
            }) if self.fallback_target_on_evict.is_some() => {
                // The upstream body (`message`) stays in the log, not in the client-facing
                // error, so internal proxy detail is not echoed back to the caller.
                tracing::warn!(
                    target = %target_id,
                    detail = %message,
                    "context window exceeded; evicting target and retrying"
                );
                let evicted_id = LlmTargetId::new(&target_id)
                    .map_err(|error| SwitchyardError::Other(error.to_string()))?;
                let mut evicted = ctx.get::<EvictedTargets>().cloned().unwrap_or_default();
                evicted.insert(evicted_id);
                ctx.insert(evicted);
                self.rewrite_evicted_pick(ctx);
                match self.call_backend_stage(ctx, &request).await {
                    Err(SwitchyardError::ContextWindowExceeded {
                        target_id: last_id, ..
                    }) => Err(SwitchyardError::ContextPoolExhausted {
                        last_target_id: last_id,
                        reason: "all attempted targets returned context-window overflow"
                            .to_string(),
                    }),
                    Ok(response) => Ok((request, response)),
                    Err(other) => Err(other),
                }
            }
            Ok(response) => Ok((request, response)),
            Err(other) => Err(other),
        }
    }

    // Runs the backend call and the response pipeline. Re-run on an evict-and-retry; the
    // request pipeline is deliberately excluded so its processors fire only once per request.
    async fn call_backend_stage(
        &self,
        ctx: &mut ProxyContext,
        request: &ChatRequest,
    ) -> Result<ChatResponse> {
        let response = self.backend.call(ctx, request).await?;
        self.response_pipeline.process(ctx, response).await
    }

    // Reroutes the picker's decision to the configured fallback when the
    // picked target has been evicted from the pool on an earlier attempt.
    // Without this rewrite, an evict-and-retry would re-pick the same
    // target deterministically and fail again.
    fn rewrite_evicted_pick(&self, ctx: &mut ProxyContext) {
        let Some(fallback) = self.fallback_target_on_evict.as_ref() else {
            return;
        };
        let picked_is_evicted = ctx
            .selected_target()
            .zip(ctx.get::<EvictedTargets>())
            .is_some_and(|(picked, evicted)| evicted.contains(picked));
        if picked_is_evicted {
            tracing::debug!(
                fallback = %fallback,
                "picked target was evicted; rewriting selection to fallback"
            );
            ctx.set_selected_target(fallback.clone());
        }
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
    fallback_target_on_evict: Option<LlmTargetId>,
}

impl ProfileBuilder<MissingBackend> {
    // Private constructor keeps callers on the type-state builder path.
    fn new() -> Self {
        Self {
            request_processors: Vec::new(),
            backend: MissingBackend,
            response_processors: Vec::new(),
            fallback_target_on_evict: None,
        }
    }

    /// Sets the backend and unlocks `build`.
    pub fn backend(self, backend: Arc<dyn LlmBackend>) -> ProfileBuilder<Arc<dyn LlmBackend>> {
        ProfileBuilder {
            request_processors: self.request_processors,
            backend,
            response_processors: self.response_processors,
            fallback_target_on_evict: self.fallback_target_on_evict,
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

impl<B> ProfileBuilder<B> {
    /// Sets the fallback target for evicted-pick rewrites. The built `Profile`
    /// will rewrite `ctx.selected_target` to this target whenever the picker
    /// lands on a target that is already in `EvictedTargets`.
    #[must_use]
    pub fn fallback_target_on_evict(mut self, target_id: LlmTargetId) -> Self {
        self.fallback_target_on_evict = Some(target_id);
        self
    }
}

impl ProfileBuilder<Arc<dyn LlmBackend>> {
    /// Builds the executable chain once a backend is present.
    pub fn build(self) -> Profile {
        Profile {
            request_pipeline: RequestPipeline::new(self.request_processors),
            backend: self.backend,
            response_pipeline: ResponsePipeline::new(self.response_processors),
            fallback_target_on_evict: self.fallback_target_on_evict,
        }
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests for the executable chain builder and call path.

    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use serde_json::json;

    use crate::context::{EvictedTargets, ProxyContext};
    use crate::error::{Result, SwitchyardError};
    use crate::ids::LlmTargetId;
    use crate::roles::{LlmBackend, RequestProcessor, ResponseProcessor};
    use crate::switchyard::Profile;
    use crate::types::{ChatRequest, ChatRequestType, ChatResponse};

    static OPENAI_CHAT_ONLY: [ChatRequestType; 1] = [ChatRequestType::OpenAiChat];

    // Constructs a target id in tests, surfacing validation failures loudly rather
    // than via `unwrap`/`expect` (project rule: failures must stay visible).
    fn target_id(value: &str) -> LlmTargetId {
        match LlmTargetId::new(value) {
            Ok(id) => id,
            Err(error) => panic!("invalid test target id {value:?}: {error}"),
        }
    }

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

    // Pins selected_target to a fixed id so subsequent passes deterministically
    // re-pick the same target — exercising the rewrite logic.
    struct PinSelectedTargetProcessor(&'static str);

    #[async_trait]
    impl RequestProcessor for PinSelectedTargetProcessor {
        async fn process(
            &self,
            ctx: &mut ProxyContext,
            request: ChatRequest,
        ) -> Result<ChatRequest> {
            ctx.set_selected_target(target_id(self.0));
            Ok(request)
        }
    }

    // Raises ContextWindowExceeded when the picked target id matches `bad_target`,
    // otherwise succeeds.
    struct OverflowOnTargetBackend {
        bad_target: &'static str,
    }

    #[async_trait]
    impl LlmBackend for OverflowOnTargetBackend {
        fn supported_request_types(&self) -> &[ChatRequestType] {
            &OPENAI_CHAT_ONLY
        }

        async fn call(
            &self,
            ctx: &mut ProxyContext,
            _request: &ChatRequest,
        ) -> Result<ChatResponse> {
            if ctx
                .selected_target()
                .is_some_and(|t| t.as_str() == self.bad_target)
            {
                return Err(SwitchyardError::ContextWindowExceeded {
                    target_id: self.bad_target.to_string(),
                    model: "test".to_string(),
                    message: "too long".to_string(),
                });
            }
            Ok(ChatResponse::openai_completion(json!({"choices": []})))
        }
    }

    // Always returns a generic Backend error (regression: must never trigger the retry).
    struct AlwaysBackendErrBackend;

    #[async_trait]
    impl LlmBackend for AlwaysBackendErrBackend {
        fn supported_request_types(&self) -> &[ChatRequestType] {
            &OPENAI_CHAT_ONLY
        }

        async fn call(
            &self,
            _ctx: &mut ProxyContext,
            _request: &ChatRequest,
        ) -> Result<ChatResponse> {
            Err(SwitchyardError::Backend("boom".to_string()))
        }
    }

    // Picker re-picks the evicted target → rewrite fires → succeeds on fallback.
    #[tokio::test]
    async fn chain_rewrites_pick_to_fallback_after_eviction() -> Result<()> {
        let profile = Profile::builder()
            .request_processor(Arc::new(PinSelectedTargetProcessor("weak")))
            .backend(Arc::new(OverflowOnTargetBackend { bad_target: "weak" }))
            .fallback_target_on_evict(target_id("strong"))
            .build();
        let mut ctx = ProxyContext::new();
        let request = ChatRequest::openai_chat(json!({"model": "x", "messages": []}));
        let _response = profile.call_with_context(&mut ctx, request).await?;
        assert_eq!(
            ctx.selected_target().map(|t| t.as_str().to_string()),
            Some("strong".to_string()),
            "rewrite_evicted_pick should swap selected_target to the fallback",
        );
        let evicted = ctx
            .get::<EvictedTargets>()
            .ok_or_else(|| SwitchyardError::Other("EvictedTargets not stamped".into()))?;
        assert!(evicted.contains(&target_id("weak")));
        Ok(())
    }

    // Fallback is the SAME target the chain just evicted: retry overflows again →
    // ContextPoolExhausted. Pins the two-overflows-collapse-to-PoolExhausted invariant.
    #[tokio::test]
    async fn chain_returns_pool_exhausted_when_both_attempts_overflow() {
        let profile = Profile::builder()
            .request_processor(Arc::new(PinSelectedTargetProcessor("weak")))
            .backend(Arc::new(OverflowOnTargetBackend { bad_target: "weak" }))
            .fallback_target_on_evict(target_id("weak"))
            .build();
        let mut ctx = ProxyContext::new();
        let request = ChatRequest::openai_chat(json!({"model": "x", "messages": []}));
        match profile.call_with_context(&mut ctx, request).await {
            Err(SwitchyardError::ContextPoolExhausted { last_target_id, .. }) => {
                assert_eq!(last_target_id, "weak");
            }
            other => panic!("expected ContextPoolExhausted, got {other:?}"),
        }
    }

    // No fallback configured → the single attempt's overflow propagates as-is.
    // Asserts the precise ContextWindowExceeded variant survives (no synthesis
    // into ContextPoolExhausted and no wasted upstream retry).
    #[tokio::test]
    async fn chain_propagates_overflow_unchanged_when_no_fallback_configured() {
        let profile = Profile::builder()
            .request_processor(Arc::new(PinSelectedTargetProcessor("weak")))
            .backend(Arc::new(OverflowOnTargetBackend { bad_target: "weak" }))
            .build();
        let mut ctx = ProxyContext::new();
        let request = ChatRequest::openai_chat(json!({"model": "x", "messages": []}));
        match profile.call_with_context(&mut ctx, request).await {
            Err(SwitchyardError::ContextWindowExceeded {
                target_id: id,
                model,
                ..
            }) => {
                assert_eq!(id, "weak");
                assert_eq!(model, "test");
            }
            other => panic!("expected ContextWindowExceeded, got {other:?}"),
        }
        assert!(
            ctx.get::<EvictedTargets>().is_none(),
            "no retry → no eviction stamp",
        );
    }

    // Non-context errors must never trigger the retry, even with a fallback configured.
    #[tokio::test]
    async fn chain_does_not_retry_on_non_context_errors() {
        let profile = Profile::builder()
            .backend(Arc::new(AlwaysBackendErrBackend))
            .fallback_target_on_evict(target_id("strong"))
            .build();
        let mut ctx = ProxyContext::new();
        let request = ChatRequest::openai_chat(json!({"model": "x", "messages": []}));
        match profile.call_with_context(&mut ctx, request).await {
            Err(SwitchyardError::Backend(msg)) => assert_eq!(msg, "boom"),
            other => panic!("expected Backend error, got {other:?}"),
        }
        assert!(ctx.get::<EvictedTargets>().is_none());
    }

    // Direct branch-coverage for `rewrite_evicted_pick`. The chain executor only
    // runs the request pipeline once per logical request — the picker can't
    // re-evaluate on retry — so the "picked != evicted" branch of the gate
    // can't be reached through `call_with_context_parts`. Hitting it here
    // ensures the gate still functions as defense-in-depth if a future chain
    // change ever re-runs the request pipeline or otherwise mutates
    // `selected_target` between attempts.

    fn profile_with_fallback() -> Profile {
        Profile::builder()
            .backend(Arc::new(AlwaysBackendErrBackend))
            .fallback_target_on_evict(target_id("strong"))
            .build()
    }

    #[test]
    fn rewrite_evicted_pick_is_noop_when_no_fallback_configured() {
        let profile = Profile::builder()
            .backend(Arc::new(AlwaysBackendErrBackend))
            .build();
        let mut ctx = ProxyContext::new();
        ctx.set_selected_target(target_id("weak"));
        let mut evicted = EvictedTargets::default();
        evicted.insert(target_id("weak"));
        ctx.insert(evicted);
        profile.rewrite_evicted_pick(&mut ctx);
        assert_eq!(
            ctx.selected_target().map(|t| t.as_str().to_string()),
            Some("weak".to_string()),
        );
    }

    #[test]
    fn rewrite_evicted_pick_is_noop_when_selected_target_unset() {
        let profile = profile_with_fallback();
        let mut ctx = ProxyContext::new();
        let mut evicted = EvictedTargets::default();
        evicted.insert(target_id("weak"));
        ctx.insert(evicted);
        profile.rewrite_evicted_pick(&mut ctx);
        assert!(ctx.selected_target().is_none());
    }

    #[test]
    fn rewrite_evicted_pick_is_noop_when_pick_not_in_evicted_set() {
        let profile = profile_with_fallback();
        let mut ctx = ProxyContext::new();
        ctx.set_selected_target(target_id("medium"));
        let mut evicted = EvictedTargets::default();
        evicted.insert(target_id("weak"));
        ctx.insert(evicted);
        profile.rewrite_evicted_pick(&mut ctx);
        assert_eq!(
            ctx.selected_target().map(|t| t.as_str().to_string()),
            Some("medium".to_string()),
        );
    }

    #[test]
    fn rewrite_evicted_pick_swaps_to_fallback_when_pick_is_evicted() {
        let profile = profile_with_fallback();
        let mut ctx = ProxyContext::new();
        ctx.set_selected_target(target_id("weak"));
        let mut evicted = EvictedTargets::default();
        evicted.insert(target_id("weak"));
        ctx.insert(evicted);
        profile.rewrite_evicted_pick(&mut ctx);
        assert_eq!(
            ctx.selected_target().map(|t| t.as_str().to_string()),
            Some("strong".to_string()),
        );
    }
}
