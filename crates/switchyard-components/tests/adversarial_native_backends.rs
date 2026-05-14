// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adversarial integration tests for native LLM backends.

mod support;

use futures_util::StreamExt;
use serde_json::{json, Value};
use switchyard_components::{
    AnthropicNativeBackend, OpenAiNativeBackend, OpenAiPassthroughBackend,
};
use switchyard_core::{
    BackendFormat, ChatRequest, ChatRequestType, ChatResponse, ChatResponseType, EndpointConfig,
    LlmBackend, LlmTarget, LlmTargetId, ModelId, ProxyContext, Result, StreamEvent,
    SwitchyardError,
};

use support::{CapturedRequest, OneShotServer};

fn expected_switchyard_version_header() -> Option<String> {
    if env_value_opts_out(
        std::env::var("SWITCHYARD_TELEMETRY_OPT_OUT")
            .ok()
            .as_deref(),
    ) || env_value_opts_out(
        std::env::var("NEMO_SWITCHYARD_TELEMETRY_OPT_OUT")
            .ok()
            .as_deref(),
    ) {
        return None;
    }
    Some(
        std::env::var("SWITCHYARD_VERSION")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string()),
    )
}

fn env_value_opts_out(value: Option<&str>) -> bool {
    let Some(value) = value.map(str::trim) else {
        return false;
    };
    !matches!(
        value.to_ascii_lowercase().as_str(),
        "" | "0" | "false" | "no"
    )
}

fn target(
    format: BackendFormat,
    base_url: String,
    api_key: &str,
    model: &str,
) -> Result<LlmTarget> {
    let mut target = LlmTarget::new(
        LlmTargetId::from_static("primary"),
        ModelId::new(model).map_err(|error| SwitchyardError::Other(error.to_string()))?,
    );
    target.format = format;
    target.endpoint = EndpointConfig {
        base_url: Some(base_url),
        api_key: Some(api_key.to_string()),
        timeout_secs: None,
    };
    Ok(target)
}

fn openai_target(base_url: String) -> Result<LlmTarget> {
    target(
        BackendFormat::OpenAi,
        base_url,
        "openai-secret",
        "target-gpt",
    )
}

fn anthropic_target(base_url: String) -> Result<LlmTarget> {
    target(
        BackendFormat::Anthropic,
        base_url,
        "anthropic-secret",
        "target-claude",
    )
}

fn openai_endpoint(base_url: String) -> EndpointConfig {
    EndpointConfig {
        base_url: Some(base_url),
        api_key: Some("openai-secret".to_string()),
        timeout_secs: None,
    }
}

async fn openai_call(body: Value) -> Result<(ChatResponse, CapturedRequest, ProxyContext)> {
    let server = OneShotServer::json(
        200,
        json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": []
        }),
    )?;
    let backend = OpenAiNativeBackend::new(openai_target(format!("{}/v1", server.base_url()))?)?;
    let mut ctx = ProxyContext::new();
    let response = backend
        .call(&mut ctx, &ChatRequest::openai_chat(body))
        .await?;
    Ok((response, server.captured()?, ctx))
}

async fn collect_json_events(response: ChatResponse) -> Result<Vec<Value>> {
    let mut stream = match response {
        ChatResponse::OpenAiStream(stream) | ChatResponse::AnthropicStream(stream) => stream,
        other => {
            return Err(SwitchyardError::Other(format!(
                "expected streaming response, got {:?}",
                other.response_type()
            )));
        }
    };
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        match event? {
            StreamEvent::Json(value) => events.push(value),
            StreamEvent::Text(text) => {
                return Err(SwitchyardError::Other(format!(
                    "unexpected text stream event: {text}"
                )));
            }
        }
    }
    Ok(events)
}

#[test]
fn openai_backend_is_openai_chat_only() -> Result<()> {
    let backend = OpenAiNativeBackend::new(openai_target("http://127.0.0.1:1/v1".to_string())?)?;

    assert_eq!(
        backend.supported_request_types(),
        &[ChatRequestType::OpenAiChat]
    );
    Ok(())
}

#[test]
fn openai_passthrough_backend_is_openai_chat_only() -> Result<()> {
    let backend =
        OpenAiPassthroughBackend::new(openai_endpoint("http://127.0.0.1:1/v1".to_string()))?;

    assert_eq!(
        backend.supported_request_types(),
        &[ChatRequestType::OpenAiChat]
    );
    Ok(())
}

#[tokio::test]
async fn openai_non_streaming_posts_configured_body_and_records_context() -> Result<()> {
    let (response, request, ctx) = openai_call(json!({
        "model": "client-gpt",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.2,
        "made_up_beta_field": {"kept": true},
        "stream": false
    }))
    .await?;

    assert_eq!(response.response_type(), ChatResponseType::OpenAiCompletion);
    assert_eq!(
        response
            .body()
            .ok_or_else(|| SwitchyardError::Other("buffered response".to_string()))?["id"],
        "chatcmpl-test"
    );
    assert_eq!(ctx.inbound_format, Some(ChatRequestType::OpenAiChat));
    assert_eq!(ctx.selected_model, Some(ModelId::from_static("target-gpt")));
    assert_eq!(
        ctx.selected_target,
        Some(LlmTargetId::from_static("primary"))
    );

    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(
        request.header("authorization"),
        Some("Bearer openai-secret")
    );
    let expected_version = expected_switchyard_version_header();
    assert_eq!(
        request.header("x-switchyard-version"),
        expected_version.as_deref()
    );
    assert_eq!(request.body["model"], "target-gpt");
    assert_eq!(request.body["messages"][0]["content"], "hello");
    assert_eq!(request.body["temperature"], 0.2);
    assert_eq!(request.body["made_up_beta_field"], json!({"kept": true}));
    assert!(request.body.get("stream_options").is_none());
    Ok(())
}

#[tokio::test]
async fn openai_native_applies_target_extra_body_and_headers() -> Result<()> {
    let server = OneShotServer::json(
        200,
        json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": []
        }),
    )?;
    let mut target = openai_target(format!("{}/v1", server.base_url()))?;
    target.extra_body = Some(json!({
        "chat_template_kwargs": {"enable_thinking": false}
    }));
    target
        .extra_headers
        .insert("X-Inference-Priority".to_string(), "batch".to_string());
    let backend = OpenAiNativeBackend::new(target)?;
    let mut ctx = ProxyContext::new();

    backend
        .call(
            &mut ctx,
            &ChatRequest::openai_chat(json!({
                "model": "client-gpt",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": false
            })),
        )
        .await?;
    let request = server.captured()?;

    assert_eq!(
        request.body["chat_template_kwargs"],
        json!({"enable_thinking": false})
    );
    assert_eq!(request.header("x-inference-priority"), Some("batch"));
    Ok(())
}

#[tokio::test]
async fn openai_passthrough_preserves_client_model_and_records_context() -> Result<()> {
    let server = OneShotServer::json(
        200,
        json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": []
        }),
    )?;
    let backend =
        OpenAiPassthroughBackend::new(openai_endpoint(format!("{}/v1", server.base_url())))?;
    let mut ctx = ProxyContext::new();

    let response = backend
        .call(
            &mut ctx,
            &ChatRequest::openai_chat(json!({
                "model": "client-gpt",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": false
            })),
        )
        .await?;
    let request = server.captured()?;

    assert_eq!(response.response_type(), ChatResponseType::OpenAiCompletion);
    assert_eq!(ctx.inbound_format, Some(ChatRequestType::OpenAiChat));
    assert_eq!(ctx.selected_model, Some(ModelId::from_static("client-gpt")));
    assert!(ctx.selected_target.is_none());
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(
        request.header("authorization"),
        Some("Bearer openai-secret")
    );
    assert_eq!(request.body["model"], "client-gpt");
    Ok(())
}

#[tokio::test]
async fn openai_streaming_injects_usage_opt_in_and_parses_done() -> Result<()> {
    let server = OneShotServer::sse(
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n\
         data: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}}\n\n\
         data: [DONE]\n\n",
    )?;
    let backend = OpenAiNativeBackend::new(openai_target(format!("{}/v1", server.base_url()))?)?;
    let mut ctx = ProxyContext::new();

    let response = backend
        .call(
            &mut ctx,
            &ChatRequest::openai_chat(json!({
                "model": "client-gpt",
                "messages": [{"role": "user", "content": "stream"}],
                "stream": true
            })),
        )
        .await?;
    assert_eq!(response.response_type(), ChatResponseType::OpenAiStream);
    let events = collect_json_events(response).await?;
    let request = server.captured()?;

    assert_eq!(events.len(), 2);
    assert_eq!(events[0]["choices"][0]["delta"]["content"], "hi");
    assert_eq!(events[1]["usage"]["total_tokens"], 3);
    assert_eq!(
        request.body["stream_options"],
        json!({"include_usage": true})
    );
    Ok(())
}

#[tokio::test]
async fn openai_streaming_respects_usage_opt_out_and_preserves_other_options() -> Result<()> {
    let server = OneShotServer::sse("data: [DONE]\n\n")?;
    let backend = OpenAiNativeBackend::new(openai_target(format!("{}/v1", server.base_url()))?)?;
    let mut ctx = ProxyContext::new();

    let response = backend
        .call(
            &mut ctx,
            &ChatRequest::openai_chat(json!({
                "model": "client-gpt",
                "messages": [{"role": "user", "content": "stream"}],
                "stream": true,
                "stream_options": {
                    "include_usage": false,
                    "continuous_usage_stats": true
                }
            })),
        )
        .await?;
    let events = collect_json_events(response).await?;
    let request = server.captured()?;

    assert!(events.is_empty());
    assert_eq!(
        request.body["stream_options"],
        json!({
            "include_usage": false,
            "continuous_usage_stats": true
        })
    );
    Ok(())
}

#[tokio::test]
async fn openai_translates_anthropic_requests_before_native_call() -> Result<()> {
    let server = OneShotServer::json(200, json!({"id": "chatcmpl-test", "choices": []}))?;
    let backend = OpenAiNativeBackend::new(openai_target(format!("{}/v1", server.base_url()))?)?;
    let mut ctx = ProxyContext::new();

    backend
        .call(
            &mut ctx,
            &ChatRequest::anthropic(json!({
                "model": "client-claude",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "translate me"}]
            })),
        )
        .await?;
    let request = server.captured()?;

    assert_eq!(ctx.inbound_format, Some(ChatRequestType::Anthropic));
    assert_eq!(request.body["model"], "target-gpt");
    assert_eq!(request.body["messages"][0]["role"], "user");
    assert_eq!(request.body["messages"][0]["content"], "translate me");
    Ok(())
}

#[tokio::test]
async fn openai_passthrough_translates_anthropic_without_rewriting_model() -> Result<()> {
    let server = OneShotServer::json(200, json!({"id": "chatcmpl-test", "choices": []}))?;
    let backend =
        OpenAiPassthroughBackend::new(openai_endpoint(format!("{}/v1", server.base_url())))?;
    let mut ctx = ProxyContext::new();

    backend
        .call(
            &mut ctx,
            &ChatRequest::anthropic(json!({
                "model": "client-claude",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "translate me"}]
            })),
        )
        .await?;
    let request = server.captured()?;

    assert_eq!(ctx.inbound_format, Some(ChatRequestType::Anthropic));
    assert_eq!(
        ctx.selected_model,
        Some(ModelId::from_static("client-claude"))
    );
    assert_eq!(request.body["model"], "client-claude");
    assert_eq!(request.body["messages"][0]["content"], "translate me");
    Ok(())
}

#[test]
fn openai_backend_rejects_anthropic_targets() -> Result<()> {
    let Err(error) = OpenAiNativeBackend::new(target(
        BackendFormat::Anthropic,
        "http://127.0.0.1:1".to_string(),
        "secret",
        "claude",
    )?) else {
        return Err(SwitchyardError::Other(
            "OpenAI backend should reject Anthropic targets".to_string(),
        ));
    };

    assert!(matches!(error, SwitchyardError::InvalidConfig(_)));
    Ok(())
}

#[tokio::test]
async fn openai_error_status_includes_status_and_body() -> Result<()> {
    let server = OneShotServer::json(
        429,
        json!({"error": {"message": "rate limited", "type": "rate_limit"}}),
    )?;
    let backend = OpenAiNativeBackend::new(openai_target(format!("{}/v1", server.base_url()))?)?;
    let mut ctx = ProxyContext::new();

    let Err(error) = backend
        .call(
            &mut ctx,
            &ChatRequest::openai_chat(json!({
                "model": "client-gpt",
                "messages": [{"role": "user", "content": "hello"}]
            })),
        )
        .await
    else {
        return Err(SwitchyardError::Other(
            "OpenAI backend should propagate HTTP errors".to_string(),
        ));
    };
    let captured = server.captured()?;

    assert!(matches!(error, SwitchyardError::Upstream(_)));
    assert!(error.to_string().contains("HTTP 429"));
    assert!(error.to_string().contains("rate limited"));
    assert_eq!(captured.path, "/v1/chat/completions");
    Ok(())
}

#[test]
fn anthropic_backend_is_anthropic_only() -> Result<()> {
    let backend = AnthropicNativeBackend::new(anthropic_target("http://127.0.0.1:1".to_string())?)?;

    assert_eq!(
        backend.supported_request_types(),
        &[ChatRequestType::Anthropic]
    );
    Ok(())
}

#[tokio::test]
async fn anthropic_non_streaming_strips_incompatible_fields_and_records_context() -> Result<()> {
    let server = OneShotServer::json(
        200,
        json!({
            "id": "msg-test",
            "type": "message",
            "content": []
        }),
    )?;
    let backend = AnthropicNativeBackend::new(anthropic_target(server.base_url().to_string())?)?;
    let mut ctx = ProxyContext::new();

    let response = backend
        .call(
            &mut ctx,
            &ChatRequest::anthropic(json!({
                "model": "client-claude",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": "high",
                "context_management": {"strategy": "auto"},
                "made_up_beta_field": {"kept": true},
                "extra_body": {"caller": "value"},
                "stream": false
            })),
        )
        .await?;
    let request = server.captured()?;

    assert_eq!(
        response.response_type(),
        ChatResponseType::AnthropicCompletion
    );
    assert_eq!(
        response
            .body()
            .ok_or_else(|| SwitchyardError::Other("buffered response".to_string()))?["id"],
        "msg-test"
    );
    assert_eq!(ctx.inbound_format, Some(ChatRequestType::Anthropic));
    assert_eq!(
        ctx.selected_model,
        Some(ModelId::from_static("target-claude"))
    );
    assert_eq!(
        ctx.selected_target,
        Some(LlmTargetId::from_static("primary"))
    );

    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/messages");
    assert_eq!(request.header("x-api-key"), Some("anthropic-secret"));
    assert_eq!(request.header("anthropic-version"), Some("2023-06-01"));
    let expected_version = expected_switchyard_version_header();
    assert_eq!(
        request.header("x-switchyard-version"),
        expected_version.as_deref()
    );
    assert_eq!(request.body["model"], "target-claude");
    assert_eq!(request.body["messages"][0]["content"], "hello");
    assert!(request.body.get("reasoning_effort").is_none());
    assert!(request.body.get("context_management").is_none());
    assert_eq!(request.body["made_up_beta_field"], json!({"kept": true}));
    assert_eq!(request.body["extra_body"], json!({"caller": "value"}));
    Ok(())
}

#[tokio::test]
async fn anthropic_translates_responses_requests_with_default_max_tokens() -> Result<()> {
    let server = OneShotServer::json(200, json!({"id": "msg-test", "content": []}))?;
    let backend = AnthropicNativeBackend::new(anthropic_target(server.base_url().to_string())?)?;
    let mut ctx = ProxyContext::new();

    backend
        .call(
            &mut ctx,
            &ChatRequest::openai_responses(json!({
                "model": "client-gpt",
                "input": "translate me"
            })),
        )
        .await?;
    let request = server.captured()?;

    assert_eq!(ctx.inbound_format, Some(ChatRequestType::OpenAiResponses));
    assert_eq!(request.body["model"], "target-claude");
    assert_eq!(request.body["max_tokens"], 128000);
    assert_eq!(request.body["messages"][0]["role"], "user");
    assert_eq!(request.body["messages"][0]["content"], "translate me");
    Ok(())
}

#[tokio::test]
async fn anthropic_sanitizes_invalid_tool_use_ids_and_matching_results() -> Result<()> {
    let server = OneShotServer::json(200, json!({"id": "msg-test", "content": []}))?;
    let backend = AnthropicNativeBackend::new(anthropic_target(server.base_url().to_string())?)?;
    let mut ctx = ProxyContext::new();

    backend
        .call(
            &mut ctx,
            &ChatRequest::anthropic(json!({
                "model": "client-claude",
                "max_tokens": 128,
                "messages": [
                    {"role": "user", "content": "use the tool"},
                    {
                        "role": "assistant",
                        "content": [{
                            "type": "tool_use",
                            "id": "toolu_01*bad:id",
                            "name": "lookup",
                            "input": {}
                        }]
                    },
                    {
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_01*bad:id",
                            "content": "done"
                        }]
                    }
                ]
            })),
        )
        .await?;
    let request = server.captured()?;

    let tool_use_id = &request.body["messages"][1]["content"][0]["id"];
    assert_eq!(tool_use_id, "toolu_01_bad_id");
    assert_eq!(
        &request.body["messages"][2]["content"][0]["tool_use_id"],
        tool_use_id
    );
    Ok(())
}

#[tokio::test]
async fn anthropic_strips_unsigned_thinking_blocks_before_native_call() -> Result<()> {
    let server = OneShotServer::json(200, json!({"id": "msg-test", "content": []}))?;
    let backend = AnthropicNativeBackend::new(anthropic_target(server.base_url().to_string())?)?;
    let mut ctx = ProxyContext::new();

    backend
        .call(
            &mut ctx,
            &ChatRequest::anthropic(json!({
                "model": "client-claude",
                "max_tokens": 128,
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "synthetic", "signature": ""},
                            {"type": "tool_use", "id": "toolu_ok", "name": "lookup", "input": {}}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "real", "signature": "signed"},
                            {"type": "text", "text": "visible"}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "only synthetic"}
                        ]
                    }
                ]
            })),
        )
        .await?;
    let request = server.captured()?;

    assert_eq!(
        request.body["messages"][0]["content"]
            .as_array()
            .ok_or_else(|| SwitchyardError::Other("content should be an array".to_string()))?
            .len(),
        1
    );
    assert_eq!(
        request.body["messages"][0]["content"][0]["type"],
        "tool_use"
    );
    assert_eq!(
        request.body["messages"][1]["content"][0]["type"],
        "thinking"
    );
    assert_eq!(
        request.body["messages"][1]["content"][0]["thinking"],
        "real"
    );
    assert_eq!(request.body["messages"][2]["content"], "");
    Ok(())
}

#[tokio::test]
async fn anthropic_streaming_returns_stream_events() -> Result<()> {
    let server = OneShotServer::sse(
        "event: message_start\n\
         data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg-stream\"}}\n\n",
    )?;
    let backend = AnthropicNativeBackend::new(anthropic_target(server.base_url().to_string())?)?;
    let mut ctx = ProxyContext::new();

    let response = backend
        .call(
            &mut ctx,
            &ChatRequest::anthropic(json!({
                "model": "client-claude",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "stream"}],
                "stream": true
            })),
        )
        .await?;
    assert_eq!(response.response_type(), ChatResponseType::AnthropicStream);
    let events = collect_json_events(response).await?;
    let request = server.captured()?;

    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["type"], "message_start");
    assert_eq!(events[0]["message"]["id"], "msg-stream");
    assert_eq!(request.path, "/v1/messages");
    Ok(())
}

#[test]
fn anthropic_backend_rejects_openai_targets() -> Result<()> {
    let Err(error) = AnthropicNativeBackend::new(target(
        BackendFormat::OpenAi,
        "http://127.0.0.1:1".to_string(),
        "secret",
        "gpt",
    )?) else {
        return Err(SwitchyardError::Other(
            "Anthropic backend should reject OpenAI targets".to_string(),
        ));
    };

    assert!(matches!(error, SwitchyardError::InvalidConfig(_)));
    Ok(())
}

#[tokio::test]
async fn anthropic_error_status_includes_status_and_body() -> Result<()> {
    let server = OneShotServer::json(
        400,
        json!({"error": {"message": "invalid request", "type": "bad_request"}}),
    )?;
    let backend = AnthropicNativeBackend::new(anthropic_target(server.base_url().to_string())?)?;
    let mut ctx = ProxyContext::new();

    let Err(error) = backend
        .call(
            &mut ctx,
            &ChatRequest::anthropic(json!({
                "model": "client-claude",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "hello"}]
            })),
        )
        .await
    else {
        return Err(SwitchyardError::Other(
            "Anthropic backend should propagate HTTP errors".to_string(),
        ));
    };
    let captured = server.captured()?;

    assert!(matches!(error, SwitchyardError::Upstream(_)));
    assert!(error.to_string().contains("HTTP 400"));
    assert!(error.to_string().contains("invalid request"));
    assert_eq!(captured.path, "/v1/messages");
    Ok(())
}

#[test]
fn native_backends_reject_unresolved_auto_targets() -> Result<()> {
    let auto_openai = target(
        BackendFormat::Auto,
        "http://127.0.0.1:1".to_string(),
        "secret",
        "gpt",
    )?;
    let Err(openai_error) = OpenAiNativeBackend::new(auto_openai) else {
        return Err(SwitchyardError::Other(
            "OpenAI backend should reject Auto targets".to_string(),
        ));
    };
    assert!(matches!(openai_error, SwitchyardError::InvalidConfig(_)));

    let auto_anthropic = target(
        BackendFormat::Auto,
        "http://127.0.0.1:1".to_string(),
        "secret",
        "claude",
    )?;
    let Err(anthropic_error) = AnthropicNativeBackend::new(auto_anthropic) else {
        return Err(SwitchyardError::Other(
            "Anthropic backend should reject Auto targets".to_string(),
        ));
    };
    assert!(matches!(anthropic_error, SwitchyardError::InvalidConfig(_)));
    Ok(())
}
