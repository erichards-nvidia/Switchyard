// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]

use std::sync::Mutex;

use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{json, Value};
use switchyard_components::{
    IntakeRequestMetadata, IntakeRequestState, IntakeSink, RequestMetadata,
};
use switchyard_core::{
    ChatRequest, ChatRequestType, ChatResponse, ModelId, ProxyContext, Result, StreamEvent,
    SwitchyardError,
};

#[derive(Default)]
pub struct RecordingSink {
    payloads: Mutex<Vec<Value>>,
    error: Mutex<Option<SwitchyardError>>,
    shutdowns: Mutex<u64>,
}

impl RecordingSink {
    pub fn with_error(error: SwitchyardError) -> Self {
        Self {
            payloads: Mutex::new(Vec::new()),
            error: Mutex::new(Some(error)),
            shutdowns: Mutex::new(0),
        }
    }

    pub fn payloads(&self) -> Result<Vec<Value>> {
        self.payloads
            .lock()
            .map_err(|_| SwitchyardError::Other("payload mutex poisoned".to_string()))
            .map(|payloads| payloads.clone())
    }

    pub fn shutdowns(&self) -> Result<u64> {
        self.shutdowns
            .lock()
            .map_err(|_| SwitchyardError::Other("shutdown mutex poisoned".to_string()))
            .map(|shutdowns| *shutdowns)
    }
}

#[async_trait]
impl IntakeSink for RecordingSink {
    async fn enqueue(&self, payload: Value) -> Result<()> {
        if let Some(error) = self
            .error
            .lock()
            .map_err(|_| SwitchyardError::Other("error mutex poisoned".to_string()))?
            .take()
        {
            return Err(error);
        }
        self.payloads
            .lock()
            .map_err(|_| SwitchyardError::Other("payload mutex poisoned".to_string()))?
            .push(payload);
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        let mut shutdowns = self
            .shutdowns
            .lock()
            .map_err(|_| SwitchyardError::Other("shutdown mutex poisoned".to_string()))?;
        *shutdowns = shutdowns.saturating_add(1);
        Ok(())
    }
}

pub fn request() -> ChatRequest {
    ChatRequest::openai_chat(json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}]
    }))
}

pub fn openai_chat_request(model: &str) -> ChatRequest {
    ChatRequest::openai_chat(json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}]
    }))
}

pub fn completion(id: &str, content: &str) -> ChatResponse {
    completion_with_usage(
        id,
        "gpt-4o",
        content,
        Some(json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})),
    )
}

pub fn completion_with_usage(
    id: &str,
    model: &str,
    content: &str,
    usage: Option<Value>,
) -> ChatResponse {
    let mut body = json!({
        "id": id,
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }]
    });
    if let (Value::Object(object), Some(usage)) = (&mut body, usage) {
        object.insert("usage".to_string(), usage);
    }
    ChatResponse::openai_completion(body)
}

pub fn opted_in_context() -> ProxyContext {
    let mut ctx = ProxyContext::new();
    ctx.selected_model = Some(ModelId::from_static("gpt-4o"));
    ctx.insert(RequestMetadata {
        session_id: Some("session-123".to_string()),
        intake: IntakeRequestMetadata {
            enabled: Some(true),
            app: Some("codex".to_string()),
            task: Some("developer-session".to_string()),
        },
    });
    ctx.insert(IntakeRequestState {
        started_at_ms: 1_700_000_000_000,
        inbound_format: ChatRequestType::OpenAiChat,
        session_id: Some("session-123".to_string()),
        skip: false,
        request_snapshot: Some(request()),
    });
    ctx
}

pub async fn drain_stream(response: ChatResponse) -> Result<Vec<StreamEvent>> {
    let mut stream = match response {
        ChatResponse::OpenAiStream(stream)
        | ChatResponse::OpenAiResponsesStream(stream)
        | ChatResponse::AnthropicStream(stream) => stream,
        other => {
            return Err(SwitchyardError::Other(format!(
                "expected stream, got {:?}",
                other.response_type()
            )));
        }
    };
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event?);
    }
    Ok(events)
}
