// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for the Rust Axum server contract.
//!
//! These tests pin Python FastAPI parity for status codes, response shapes,
//! model routing, streaming framing, and stats endpoint behavior.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use switchyard_components::{BuildResources, StatsAccumulator, SwitchyardTable};
use switchyard_core::{
    ChatRequest, ChatRequestType, ChatResponse, LlmBackend, ModelId, Profile, ProxyContext, Result,
    StreamEvent, SwitchyardError,
};
use switchyard_server::{build_switchyard_router, ServerState};
use tower::ServiceExt;

static ALL_REQUEST_TYPES: [ChatRequestType; 3] = [
    ChatRequestType::OpenAiChat,
    ChatRequestType::OpenAiResponses,
    ChatRequestType::Anthropic,
];

// Backend fixture that returns one preconfigured response and records request formats.
struct StaticBackend {
    response: Mutex<Option<ChatResponse>>,
    seen_types: Mutex<Vec<ChatRequestType>>,
}

impl StaticBackend {
    // Creates a fixture backend with a single consumable response.
    fn new(response: ChatResponse) -> Self {
        Self {
            response: Mutex::new(Some(response)),
            seen_types: Mutex::new(Vec::new()),
        }
    }

    // Returns the request formats observed by this backend.
    fn seen_types(&self) -> Result<Vec<ChatRequestType>> {
        self.seen_types
            .lock()
            .map(|seen| seen.clone())
            .map_err(|_| SwitchyardError::Other("seen types mutex poisoned".to_string()))
    }
}

#[async_trait]
impl LlmBackend for StaticBackend {
    // The fixture supports all endpoint formats so translation can be tested.
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &ALL_REQUEST_TYPES
    }

    // Records the inbound request type and returns the configured response.
    async fn call(&self, _ctx: &mut ProxyContext, request: &ChatRequest) -> Result<ChatResponse> {
        self.seen_types
            .lock()
            .map_err(|_| SwitchyardError::Other("seen types mutex poisoned".to_string()))?
            .push(request.request_type());

        self.response
            .lock()
            .map_err(|_| SwitchyardError::Other("response mutex poisoned".to_string()))?
            .take()
            .ok_or_else(|| SwitchyardError::Other("backend response already consumed".to_string()))
    }
}

// Backend fixture that always fails to exercise error mapping.
struct FailingBackend;

#[async_trait]
impl LlmBackend for FailingBackend {
    // The failing fixture supports all formats so only backend failure is tested.
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &ALL_REQUEST_TYPES
    }

    // Always returns a backend error for server error mapping coverage.
    async fn call(&self, _ctx: &mut ProxyContext, _request: &ChatRequest) -> Result<ChatResponse> {
        Err(SwitchyardError::Backend("backend unavailable".to_string()))
    }
}

// Health should match the Python app's minimal success payload.
#[tokio::test]
async fn health_matches_python_app() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let app = build_switchyard_router(state_for_model("health-model", backend)?);

    let response = app.oneshot(request("GET", "/health", None)?).await?;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_body(response).await?, json!({"status": "ok"}));
    Ok(())
}

// Empty tables still mount routes but cannot serve model requests.
#[tokio::test]
async fn empty_table_exposes_routes_but_rejects_llm_calls() -> TestResult {
    let app = build_switchyard_router(ServerState::new(SwitchyardTable::new()));

    let response = app
        .oneshot(request(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "client-model", "messages": [{"role": "user", "content": "hi"}]})),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = json_body(response).await?;
    assert_eq!(body["error"]["type"], "model_not_found");
    assert_eq!(body["error"]["code"], "model_not_found");
    Ok(())
}

// OpenAI Chat requests should run the selected route and return OpenAI JSON.
#[tokio::test]
async fn chat_completions_runs_route_and_returns_openai_body() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "served-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    }))));
    let app = build_switchyard_router(state_for_model("client-model", Arc::clone(&backend))?);

    let response = app
        .oneshot(request(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "client-model", "messages": [{"role": "user", "content": "hi"}]})),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        json_body(response).await?["choices"][0]["message"]["content"],
        "hello"
    );
    assert_eq!(backend.seen_types()?, vec![ChatRequestType::OpenAiChat]);
    Ok(())
}

// Backend failures should be converted into JSON server errors.
#[tokio::test]
async fn backend_error_returns_json_error_response() -> TestResult {
    let app = build_switchyard_router(state_for_model("client-model", Arc::new(FailingBackend))?);

    let response = app
        .oneshot(request(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "client-model", "messages": [{"role": "user", "content": "hi"}]})),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = json_body(response).await?;
    assert_eq!(body["error"]["type"], "switchyard_error");
    assert_eq!(body["error"]["code"], "switchyard_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("backend unavailable"));
    Ok(())
}

// Anthropic endpoint should translate OpenAI backend responses to Messages JSON.
#[tokio::test]
async fn anthropic_messages_translates_openai_backend_response() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "served-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    }))));
    let app = build_switchyard_router(state_for_model("claude-client", backend)?);

    let response = app
        .oneshot(request(
            "POST",
            "/v1/messages",
            Some(json!({
                "model": "claude-client",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}]
            })),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await?;
    assert_eq!(body["type"], "message");
    assert_eq!(body["content"][0]["type"], "text");
    assert_eq!(body["content"][0]["text"], "hello");
    Ok(())
}

// Responses endpoint should translate OpenAI Chat backend responses.
#[tokio::test]
async fn responses_endpoint_translates_openai_backend_response() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "served-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    }))));
    let app = build_switchyard_router(state_for_model("responses-client", backend)?);

    let response = app
        .oneshot(request(
            "POST",
            "/v1/responses",
            Some(json!({"model": "responses-client", "input": "hi"})),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await?;
    assert_eq!(body["object"], "response");
    assert_eq!(body["output"][0]["content"][0]["text"], "hello");
    Ok(())
}

// `/v1/models` should preserve the Python-compatible list envelope.
#[tokio::test]
async fn models_endpoint_matches_python_shape() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let mut table = SwitchyardTable::new();
    table.insert(
        ModelId::from_static("served-model"),
        profile_with_backend(backend),
    )?;
    let app = build_switchyard_router(ServerState::from_table(table));

    let response = app.oneshot(request("GET", "/v1/models", None)?).await?;

    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await?;
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], "served-model");
    assert_eq!(body["data"][0]["object"], "model");
    assert_eq!(body["data"][0]["type"], "model");
    assert_eq!(body["data"][0]["display_name"], "served-model");
    assert_eq!(body["first_id"], "served-model");
    assert_eq!(body["last_id"], "served-model");
    assert_eq!(body["has_more"], false);
    Ok(())
}

// Requests should dispatch by model and advertise every configured route.
#[tokio::test]
async fn table_state_dispatches_by_request_model_and_advertises_routes() -> TestResult {
    let alpha_backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!({
        "id": "chatcmpl-alpha",
        "object": "chat.completion",
        "model": "alpha-upstream",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "alpha"},
            "finish_reason": "stop"
        }]
    }))));
    let beta_backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!({
        "id": "chatcmpl-beta",
        "object": "chat.completion",
        "model": "beta-upstream",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "beta"},
            "finish_reason": "stop"
        }]
    }))));
    let mut table = SwitchyardTable::new();
    table.insert(
        ModelId::from_static("alpha-profile"),
        profile_with_backend(alpha_backend),
    )?;
    table.insert(
        ModelId::from_static("beta-profile"),
        profile_with_backend(Arc::clone(&beta_backend)),
    )?;
    let app = build_switchyard_router(ServerState::from_table(table));

    let models = app
        .clone()
        .oneshot(request("GET", "/v1/models", None)?)
        .await?;
    let models_body = json_body(models).await?;
    assert_eq!(models_body["data"][0]["id"], "alpha-profile");
    assert_eq!(models_body["data"][1]["id"], "beta-profile");

    let response = app
        .oneshot(request(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "beta-profile", "messages": [{"role": "user", "content": "hi"}]})),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await?;
    assert_eq!(body["choices"][0]["message"]["content"], "beta");
    assert_eq!(
        beta_backend.seen_types()?,
        vec![ChatRequestType::OpenAiChat]
    );
    Ok(())
}

// Missing or unknown request models should produce typed client errors.
#[tokio::test]
async fn table_state_rejects_missing_and_unknown_request_models() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let mut table = SwitchyardTable::new();
    table.insert(
        ModelId::from_static("known-profile"),
        profile_with_backend(backend),
    )?;
    let app = build_switchyard_router(ServerState::from_table(table));

    let missing = app
        .clone()
        .oneshot(request(
            "POST",
            "/v1/chat/completions",
            Some(json!({"messages": [{"role": "user", "content": "hi"}]})),
        )?)
        .await?;
    assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        json_body(missing).await?["error"]["type"],
        "invalid_request_error"
    );

    let unknown = app
        .oneshot(request(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "unknown-profile", "messages": [{"role": "user", "content": "hi"}]})),
        )?)
        .await?;
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        json_body(unknown).await?["error"]["type"],
        "model_not_found"
    );
    Ok(())
}

// Empty `messages` is a client error and must be rejected with a 400 before
// the request reaches the backend, never surfacing as an opaque upstream 5xx.
#[tokio::test]
async fn table_state_rejects_empty_messages_with_400() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let app = build_switchyard_router(state_for_model("client-model", backend)?);

    let response = app
        .oneshot(request(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "client-model", "messages": []})),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        json_body(response).await?["error"]["type"],
        "invalid_request_error"
    );
    Ok(())
}

// Single-route tables should expose one model entry with stable pagination fields.
#[tokio::test]
async fn models_endpoint_returns_table_entries_for_single_route() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let app = build_switchyard_router(state_for_model("client-model", backend)?);

    let response = app.oneshot(request("GET", "/v1/models", None)?).await?;

    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await?;
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], "client-model");
    assert_eq!(body["first_id"], "client-model");
    assert_eq!(body["last_id"], "client-model");
    assert_eq!(body["has_more"], false);
    Ok(())
}

// OpenAI Chat streams should use data-only SSE frames and `[DONE]`.
#[tokio::test]
async fn streaming_chat_completions_are_sse_framed_with_done() -> TestResult {
    let stream = futures_util::stream::iter([Ok(StreamEvent::Json(json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "model": "served-model",
        "choices": [{
            "index": 0,
            "delta": {"content": "hello"},
            "finish_reason": null
        }]
    })))]);
    let backend = Arc::new(StaticBackend::new(ChatResponse::OpenAiStream(Box::pin(
        stream,
    ))));
    let app = build_switchyard_router(state_for_model("client-model", backend)?);

    let response = app
        .oneshot(request(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "client-model", "messages": [{"role": "user", "content": "hi"}], "stream": true})),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::OK);
    let body = text_body(response).await?;
    assert!(body.contains("data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}"));
    assert!(body.contains("data: [DONE]"));
    Ok(())
}

// Anthropic streams should use named SSE frames and no OpenAI `[DONE]`.
#[tokio::test]
async fn streaming_anthropic_messages_are_named_sse_without_done() -> TestResult {
    let stream = futures_util::stream::iter([Ok(StreamEvent::Json(json!({
        "type": "message_start",
        "message": {
            "id": "msg-test",
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": "claude-test",
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": 1, "output_tokens": 0}
        }
    })))]);
    let backend = Arc::new(StaticBackend::new(ChatResponse::AnthropicStream(Box::pin(
        stream,
    ))));
    let app = build_switchyard_router(state_for_model("claude-client", backend)?);

    let response = app
        .oneshot(request(
            "POST",
            "/v1/messages",
            Some(json!({
                "model": "claude-client",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::OK);
    let body = text_body(response).await?;
    assert!(body.contains("event: message_start"));
    assert!(body.contains("\"type\":\"message_start\""));
    assert!(!body.contains("[DONE]"));
    Ok(())
}

// Responses streams should use named SSE frames and no OpenAI `[DONE]`.
#[tokio::test]
async fn streaming_responses_are_named_sse_without_done() -> TestResult {
    let stream = futures_util::stream::iter([Ok(StreamEvent::Json(json!({
        "type": "response.output_text.delta",
        "delta": "hello",
    })))]);
    let backend = Arc::new(StaticBackend::new(ChatResponse::OpenAiResponsesStream(
        Box::pin(stream),
    )));
    let app = build_switchyard_router(state_for_model("responses-client", backend)?);

    let response = app
        .oneshot(request(
            "POST",
            "/v1/responses",
            Some(json!({"model": "responses-client", "input": "hi", "stream": true})),
        )?)
        .await?;

    assert_eq!(response.status(), StatusCode::OK);
    let body = text_body(response).await?;
    assert!(body.contains("event: response.output_text.delta"));
    assert!(body.contains("\"delta\":\"hello\""));
    assert!(!body.contains("[DONE]"));
    Ok(())
}

// Legacy stats routes and routing stats aliases should read the same accumulator.
#[tokio::test]
async fn stats_aliases_share_the_same_accumulator() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let stats = StatsAccumulator::new();
    stats.record_success("served-model", Some(12.0), Some("strong"))?;
    let app = build_switchyard_router(state_for_model_with_stats("served-model", backend, stats)?);

    let native = app
        .clone()
        .oneshot(request("GET", "/v1/stats", None)?)
        .await?;
    let alias = app
        .oneshot(request("GET", "/v1/routing/stats", None)?)
        .await?;

    assert_eq!(native.status(), StatusCode::OK);
    assert_eq!(alias.status(), StatusCode::OK);
    assert_eq!(json_body(native).await?, json_body(alias).await?);
    Ok(())
}

// Stats reset should match the Python server's JSON acknowledgement.
#[tokio::test]
async fn stats_reset_matches_python_shape() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let stats = StatsAccumulator::new();
    stats.record_success("served-model", Some(12.0), Some("strong"))?;
    let app = build_switchyard_router(state_for_model_with_stats("served-model", backend, stats)?);

    let response = app
        .oneshot(request("POST", "/v1/routing/stats/reset", None)?)
        .await?;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_body(response).await?, json!({"status": "reset"}));
    Ok(())
}

// Stats endpoints should not be mounted when the table has no stats resources.
#[tokio::test]
async fn stats_routes_are_absent_when_stats_are_not_configured_like_python_app() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let app = build_switchyard_router(state_for_model("served-model", backend)?);

    let response = app.oneshot(request("GET", "/v1/stats", None)?).await?;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(response).await?, json!({"detail": "Not Found"}));
    Ok(())
}

// Unknown HTTP paths should retain the FastAPI-style 404 body.
#[tokio::test]
async fn unknown_routes_match_fastapi_not_found_shape() -> TestResult {
    let backend = Arc::new(StaticBackend::new(ChatResponse::openai_completion(json!(
        {}
    ))));
    let app = build_switchyard_router(state_for_model("served-model", backend)?);

    let response = app.oneshot(request("GET", "/missing", None)?).await?;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(response).await?, json!({"detail": "Not Found"}));
    Ok(())
}

// Builds a minimal executable profile around a test backend.
fn profile_with_backend<B>(backend: Arc<B>) -> Profile
where
    B: LlmBackend + 'static,
{
    let backend: Arc<dyn LlmBackend> = backend;
    Profile::new([], backend, [])
}

// Builds server state containing one routable model.
fn state_for_model<B>(model_id: &'static str, backend: Arc<B>) -> TestResult<ServerState>
where
    B: LlmBackend + 'static,
{
    let mut table = SwitchyardTable::new();
    table.insert(
        ModelId::from_static(model_id),
        profile_with_backend(backend),
    )?;
    Ok(ServerState::new(table))
}

// Builds server state containing one routable model and shared stats resources.
fn state_for_model_with_stats<B>(
    model_id: &'static str,
    backend: Arc<B>,
    stats: StatsAccumulator,
) -> TestResult<ServerState>
where
    B: LlmBackend + 'static,
{
    let resources = BuildResources::with_stats_accumulator(stats);
    let mut table = SwitchyardTable::with_resources(resources).with_stats_enabled(true);
    table.insert(
        ModelId::from_static(model_id),
        profile_with_backend(backend),
    )?;
    Ok(ServerState::new(table))
}

// Builds a JSON request body for Axum's `oneshot` test path.
fn request(method: &str, uri: &str, body: Option<Value>) -> TestResult<Request<Body>> {
    let builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json");
    let body = body.map_or_else(Body::empty, |body| Body::from(body.to_string()));
    Ok(builder.body(body)?)
}

// Reads an Axum response body as JSON.
async fn json_body(response: axum::response::Response) -> TestResult<Value> {
    let bytes = response.into_body().collect().await?.to_bytes();
    Ok(serde_json::from_slice(&bytes)?)
}

// Reads an Axum response body as UTF-8 text.
async fn text_body(response: axum::response::Response) -> TestResult<String> {
    let bytes = response.into_body().collect().await?.to_bytes();
    Ok(String::from_utf8(bytes.to_vec())?)
}

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
