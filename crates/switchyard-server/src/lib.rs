// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust HTTP server surface for Switchyard routes.
//!
//! The MVP mirrors the Python FastAPI app's public routes while reusing the
//! existing Rust route and translation contracts.

mod model_listing;
mod response;
mod sse;

use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use switchyard_components::SwitchyardTable;
use switchyard_core::{ChatRequest, ProxyContext, Result, SwitchyardError};
use switchyard_translation::{TranslationEngine, TranslationPolicy, WireFormat};
use tokio::net::{TcpListener, TcpSocket};

use crate::model_listing::{model_listings, ServedModel};
use crate::response::{translate_chain_response, TranslatedResponse};

/// Default TCP listen backlog used by the Rust server.
pub const DEFAULT_LISTEN_BACKLOG: u32 = 65_535;

/// Shared server state used by all endpoint handlers.
#[derive(Clone)]
pub struct ServerState {
    table: Arc<SwitchyardTable>,
    translation: Arc<TranslationEngine>,
    translation_policy: TranslationPolicy,
}

impl ServerState {
    /// Creates server state for a configured table of model/profile routes.
    pub fn new(table: SwitchyardTable) -> Self {
        Self {
            table: Arc::new(table),
            translation: Arc::new(TranslationEngine::default()),
            translation_policy: TranslationPolicy::default(),
        }
    }

    /// Creates server state for a configured table of model/profile routes.
    pub fn from_table(table: SwitchyardTable) -> Self {
        Self::new(table)
    }

    /// Returns whether the router should mount stats endpoints.
    fn has_stats(&self) -> bool {
        self.table.stats_enabled()
    }

    /// Starts all configured route chains before accepting traffic.
    async fn startup(&self) -> Result<()> {
        self.table.startup().await
    }

    /// Shuts down all configured route chains after server termination.
    async fn shutdown(&self) -> Result<()> {
        self.table.shutdown().await
    }

    /// Dispatches one request through the table while preserving request context.
    async fn call_with_context(
        &self,
        ctx: &mut ProxyContext,
        request: ChatRequest,
    ) -> Result<switchyard_core::ChatResponse> {
        self.table.call_with_context(ctx, request).await
    }
}

/// Builds an Axum router with the same primary endpoint paths as the Python FastAPI app.
pub fn build_switchyard_router(state: ServerState) -> Router {
    let include_stats = state.has_stats();
    // Keep endpoint paths aligned with the Python FastAPI app so clients can
    // switch binaries without changing URLs.
    let mut router = Router::new()
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/responses", post(openai_responses))
        .route("/v1/models", get(models))
        .route("/health", get(health));

    if include_stats {
        router = router
            .route("/v1/stats", get(stats))
            .route("/v1/stats/reset", post(reset_stats))
            .route("/v1/routing/stats", get(stats))
            .route("/v1/routing/stats/reset", post(reset_stats));
    }

    router.fallback(not_found).with_state(state)
}

/// Serves a Switchyard router on an already-bound TCP listener.
pub async fn serve(listener: TcpListener, state: ServerState) -> Result<()> {
    state.startup().await?;
    // Axum owns the listener until shutdown, while Switchyard lifecycle remains
    // explicit so backend resources are cleaned up even after server errors.
    let serve_result = axum::serve(listener, build_switchyard_router(state.clone()))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(server_io_error);
    let shutdown_result = state.shutdown().await;

    serve_result.and(shutdown_result)
}

/// Binds and serves a Switchyard router.
pub async fn serve_addr(addr: SocketAddr, state: ServerState) -> Result<()> {
    serve_addr_with_backlog(addr, DEFAULT_LISTEN_BACKLOG, state).await
}

/// Binds with an explicit TCP listen backlog and serves a Switchyard router.
pub async fn serve_addr_with_backlog(
    addr: SocketAddr,
    backlog: u32,
    state: ServerState,
) -> Result<()> {
    let listener = bind_tcp_listener(addr, backlog)?;
    serve(listener, state).await
}

fn bind_tcp_listener(addr: SocketAddr, backlog: u32) -> Result<TcpListener> {
    // Use Tokio's TcpSocket so the server can set a large listen backlog before
    // converting to a listener.
    let socket = if addr.is_ipv4() {
        TcpSocket::new_v4()
    } else {
        TcpSocket::new_v6()
    }
    .map_err(server_io_error)?;

    socket.set_reuseaddr(true).map_err(server_io_error)?;
    socket.bind(addr).map_err(server_io_error)?;
    socket.listen(backlog).map_err(server_io_error)
}

/// Converts IO failures into Switchyard's crate-wide error type.
fn server_io_error(error: std::io::Error) -> SwitchyardError {
    SwitchyardError::Other(error.to_string())
}

/// Waits for Ctrl-C and logs setup failures without panicking.
async fn shutdown_signal() {
    if let Err(error) = tokio::signal::ctrl_c().await {
        tracing::warn!(error = %error, "failed to install ctrl-c shutdown signal");
    }
}

/// Handles OpenAI Chat Completions requests.
async fn openai_chat_completions(
    State(state): State<ServerState>,
    Json(body): Json<Value>,
) -> Response {
    handle_llm_request(
        state,
        ChatRequest::openai_chat(body),
        WireFormat::OpenAiChat,
    )
    .await
}

/// Handles Anthropic Messages requests.
async fn anthropic_messages(State(state): State<ServerState>, Json(body): Json<Value>) -> Response {
    handle_llm_request(
        state,
        ChatRequest::anthropic(body),
        WireFormat::AnthropicMessages,
    )
    .await
}

/// Handles OpenAI Responses requests.
async fn openai_responses(State(state): State<ServerState>, Json(body): Json<Value>) -> Response {
    handle_llm_request(
        state,
        ChatRequest::openai_responses(body),
        WireFormat::OpenAiResponses,
    )
    .await
}

/// Runs a normalized request through Switchyard and translates the response back.
async fn handle_llm_request(
    state: ServerState,
    request: ChatRequest,
    target_format: WireFormat,
) -> Response {
    // Reject structurally valid but semantically invalid input (e.g. empty
    // `messages`) here so it fails fast with a 4xx instead of reaching the
    // backend and surfacing as an opaque upstream 5xx.
    if let Err(error) = request.validate() {
        return llm_error(error);
    }
    let mut ctx = ProxyContext::new();
    // The request model selects the route from `SwitchyardTable`; each chain
    // can then rewrite or route to a concrete upstream target.
    let response = match state.call_with_context(&mut ctx, request).await {
        Ok(response) => response,
        Err(error) => return llm_error(error),
    };

    // Backends may return any supported wire format, so the server translates
    // the chain result to match the inbound endpoint.
    match translate_chain_response(
        response,
        target_format,
        Arc::clone(&state.translation),
        state.translation_policy.clone(),
    ) {
        Ok(TranslatedResponse::Buffered(body)) => Json(body).into_response(),
        Ok(TranslatedResponse::Stream(stream)) => stream.into_response(),
        Err(error) => server_error(error.to_string()),
    }
}

/// Maps expected routing/config failures to OpenAI-style JSON errors.
fn llm_error(error: SwitchyardError) -> Response {
    match error {
        SwitchyardError::ModelNotFound { model } => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!("No route registered for model {}", model.as_str()),
                    "type": "model_not_found",
                    "code": "model_not_found",
                }
            })),
        )
            .into_response(),
        SwitchyardError::InvalidConfig(message) | SwitchyardError::InvalidRequest(message) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "code": "invalid_request_error",
                }
            })),
        )
            .into_response(),
        error => server_error(error.to_string()),
    }
}

/// Returns the OpenAI-compatible model list from the route table.
async fn models(State(state): State<ServerState>) -> Json<Value> {
    let entries = model_listings(state.table.as_ref())
        .into_iter()
        .map(|entry| model_entry_json(&entry))
        .collect::<Vec<_>>();
    let first_id = entries
        .first()
        .and_then(|entry| entry.get("id"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let last_id = entries
        .last()
        .and_then(|entry| entry.get("id"))
        .and_then(Value::as_str)
        .map(str::to_string);

    Json(json!({
        "object": "list",
        "data": entries,
        "first_id": first_id,
        "last_id": last_id,
        "has_more": false,
    }))
}

/// Returns the current shared stats snapshot when stats are enabled.
async fn stats(State(state): State<ServerState>) -> Response {
    let Some(stats) = state.table.stats_accumulator() else {
        return not_found().await;
    };

    match stats.snapshot() {
        Ok(snapshot) => Json(json!(snapshot)).into_response(),
        Err(error) => server_error(error.to_string()),
    }
}

/// Resets the shared stats accumulator when stats are enabled.
async fn reset_stats(State(state): State<ServerState>) -> Response {
    let Some(stats) = state.table.stats_accumulator() else {
        return not_found().await;
    };

    match stats.reset() {
        Ok(()) => Json(json!({"status": "reset"})).into_response(),
        Err(error) => server_error(error.to_string()),
    }
}

/// Health probe compatible with the Python server.
async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

/// Default FastAPI-compatible 404 payload.
async fn not_found() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "detail": "Not Found",
        })),
    )
        .into_response()
}

/// Converts one advertised model entry into the `/v1/models` payload shape.
fn model_entry_json(entry: &ServedModel) -> Value {
    json!({
        "id": entry.id.as_str(),
        "object": "model",
        "type": "model",
        "display_name": entry.display_name,
    })
}

/// Returns the generic JSON error shape for unexpected server failures.
fn server_error(message: String) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({
            "error": {
                "message": message,
                "type": "switchyard_error",
                "code": "switchyard_error",
            }
        })),
    )
        .into_response()
}
