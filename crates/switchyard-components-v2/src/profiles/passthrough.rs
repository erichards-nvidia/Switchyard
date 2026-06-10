// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passthrough profile implemented as a single profile-owned runtime.

use std::time::Instant;

use async_trait::async_trait;
use switchyard_components::stats::usage_from_body;
use switchyard_components::StatsAccumulator;
use switchyard_core::{ChatRequest, ChatResponse, LlmTarget, Result};

use crate::backend::{native_target_backend, TargetBackend};
use crate::profile_stats_accumulator;
use crate::{profile_config, Profile, ProfileConfig};

/// Config for the flatter passthrough profile.
#[profile_config("passthrough")]
pub struct PassthroughProfileConfig {
    /// Target served by this profile without routing.
    #[profile_target]
    pub target: LlmTarget,
}

impl ProfileConfig for PassthroughProfileConfig {
    type Runtime = PassthroughProfile;

    /// Builds the runtime profile using the existing native backend stack.
    fn build(&self) -> Result<Self::Runtime> {
        Ok(PassthroughProfile {
            backend: native_target_backend(self.target.clone())?,
            stats: profile_stats_accumulator(),
        })
    }
}

/// Passthrough profile in the flatter design.
pub struct PassthroughProfile {
    backend: TargetBackend,
    stats: StatsAccumulator,
}

#[async_trait]
impl Profile for PassthroughProfile {
    /// Leaves the request unchanged before the backend call.
    async fn process(&self, request: ChatRequest) -> Result<ChatRequest> {
        Ok(request)
    }

    /// Leaves the response unchanged after the backend call.
    async fn rprocess(&self, response: ChatResponse) -> Result<ChatResponse> {
        Ok(response)
    }

    /// Executes passthrough by composing the hook methods around one backend call.
    ///
    /// Passthrough has no per-call routing decision to preserve, so `run()` can use the
    /// straightforward `process -> backend -> rprocess` shape described by the
    /// [`Profile`] trait. Profiles that select targets dynamically may use a different
    /// internal flow while still exposing the same public lifecycle methods.
    async fn run(&self, request: ChatRequest) -> Result<ChatResponse> {
        let profile_started_at = Instant::now();
        let request = self.process(request).await?;
        let target_model = self.backend.target().model.clone();
        let backend_started_at = Instant::now();
        let response = match self.backend.call(request).await {
            Ok(response) => response,
            Err(error) => {
                self.stats.record_error(target_model.as_str(), None)?;
                return Err(error);
            }
        };
        let backend_latency_ms = backend_started_at.elapsed().as_secs_f64() * 1000.0;
        self.stats
            .record_success(target_model.to_string(), Some(backend_latency_ms), None)?;
        let total_latency_ms = profile_started_at.elapsed().as_secs_f64() * 1000.0;
        let routing_overhead_ms = (total_latency_ms - backend_latency_ms).max(0.0);
        let usage = response.body().map(usage_from_body).unwrap_or_default();
        self.stats.record_usage(
            target_model.to_string(),
            usage,
            Some(total_latency_ms),
            Some(routing_overhead_ms),
            None,
        )?;
        self.rprocess(response).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use serde_json::{json, Value};
    use switchyard_core::{BackendFormat, LlmTargetId, ModelId, SwitchyardError};

    use crate::backend::{ProfileBackend, TargetBackend};

    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct ObservedCall {
        body: Value,
    }

    struct TestBackend {
        calls: Arc<Mutex<Vec<ObservedCall>>>,
    }

    #[async_trait]
    impl ProfileBackend for TestBackend {
        async fn call(&self, request: ChatRequest) -> Result<ChatResponse> {
            self.calls
                .lock()
                .map_err(|_| SwitchyardError::Other("calls mutex poisoned".to_string()))?
                .push(ObservedCall {
                    body: request.body().clone(),
                });
            Ok(ChatResponse::openai_completion(json!({
                "model": request.model(),
                "served_model": request.model(),
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                },
            })))
        }
    }

    fn target(id: &str, model: &str) -> Result<LlmTarget> {
        let mut target = LlmTarget::new(LlmTargetId::new(id)?, ModelId::new(model)?);
        target.format = BackendFormat::OpenAi;
        Ok(target)
    }

    fn backend(target: &LlmTarget, calls: Arc<Mutex<Vec<ObservedCall>>>) -> TargetBackend {
        TargetBackend::new(target.clone(), Arc::new(TestBackend { calls }))
    }

    fn observed(calls: &Arc<Mutex<Vec<ObservedCall>>>) -> Result<Vec<ObservedCall>> {
        calls
            .lock()
            .map(|calls| calls.clone())
            .map_err(|_| SwitchyardError::Other("calls mutex poisoned".to_string()))
    }

    fn profile(target: LlmTarget) -> Result<(PassthroughProfile, Arc<Mutex<Vec<ObservedCall>>>)> {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let profile = PassthroughProfile {
            backend: backend(&target, calls.clone()),
            stats: StatsAccumulator::new(),
        };
        Ok((profile, calls))
    }

    #[tokio::test]
    async fn passthrough_profile_calls_single_target_backend() -> Result<()> {
        let (profile, calls) = profile(target("direct", "provider/model")?)?;

        let response = profile
            .run(ChatRequest::openai_chat(json!({
                "model": "client/model",
                "messages": [{"role": "user", "content": "hi"}],
            })))
            .await?;

        let calls = observed(&calls)?;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].body["model"], "provider/model");
        match response {
            ChatResponse::OpenAiCompletion(body) => {
                assert_eq!(body.body()["served_model"], "provider/model");
            }
            _ => return Err(SwitchyardError::Other("unexpected response shape".into())),
        }
        Ok(())
    }

    #[tokio::test]
    async fn run_records_stats_for_single_target() -> Result<()> {
        let (profile, _calls) = profile(target("direct", "provider/model")?)?;

        let _response = profile
            .run(ChatRequest::openai_chat(json!({
                "model": "client/model",
                "messages": [],
            })))
            .await?;

        let snapshot = profile.stats.snapshot()?;
        assert_eq!(snapshot.total_requests, 1);
        assert_eq!(snapshot.total_tokens.prompt, 5);
        assert_eq!(snapshot.total_tokens.completion, 3);
        let model = snapshot.models.get("provider/model").ok_or_else(|| {
            SwitchyardError::Other("provider model stats should be present".into())
        })?;
        assert_eq!(model.calls, 1);
        assert_eq!(model.tier, None);
        Ok(())
    }

    #[tokio::test]
    async fn process_only_returns_request_unchanged_and_does_not_call_backend() -> Result<()> {
        let (profile, calls) = profile(target("direct", "provider/model")?)?;
        let request = ChatRequest::openai_chat(json!({
            "model": "client/model",
            "messages": [],
        }));

        let processed = profile.process(request.clone()).await?;

        assert_eq!(processed.body(), request.body());
        assert!(observed(&calls)?.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn rprocess_only_returns_response_unchanged() -> Result<()> {
        let (profile, calls) = profile(target("direct", "provider/model")?)?;
        let response = ChatResponse::openai_completion(json!({"ok": true}));

        let processed = profile.rprocess(response).await?;

        match processed {
            ChatResponse::OpenAiCompletion(body) => assert_eq!(body.body()["ok"], true),
            _ => return Err(SwitchyardError::Other("unexpected response shape".into())),
        }
        assert!(observed(&calls)?.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn malformed_body_still_gets_target_model_for_single_target_backend() -> Result<()> {
        let (profile, calls) = profile(target("direct", "provider/model")?)?;

        let _response = profile
            .run(ChatRequest::openai_chat(json!("bad-body")))
            .await?;

        let calls = observed(&calls)?;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].body, json!({"model": "provider/model"}));
        Ok(())
    }
}
