// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Intake payload tests for Python-compatible payload shape and metadata.

mod support;

use serde_json::{json, Value};
use switchyard_components::{
    IntakePayloadBuilder, IntakeRequestMetadata, IntakeRequestState, IntakeSinkConfig,
    RandomRoutingDecision, RandomRoutingTier, RequestMetadata, StatsRouteLabel,
};
use switchyard_core::{ChatRequest, ChatRequestType, LlmTargetId, ModelId, ProxyContext, Result};

use support::intake::{
    completion, completion_with_usage, openai_chat_request, record_backend_selection,
};

// Test helper mirrors runtime telemetry version resolution.
fn expected_switchyard_version() -> String {
    std::env::var("SWITCHYARD_VERSION")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string())
}

// Responses requests are normalized to Chat payloads and synthetic stream IDs are hidden.
#[test]
fn payload_builder_normalizes_responses_request_and_omits_synthetic_external_id() -> Result<()> {
    let builder = IntakePayloadBuilder::new(IntakeSinkConfig {
        workspace: Some("default".to_string()),
        ..IntakeSinkConfig::default()
    });
    let request = ChatRequest::openai_responses(json!({
        "model": "gpt-4o",
        "input": "say hi"
    }));
    let mut ctx = ProxyContext::new();
    record_backend_selection(&mut ctx, ModelId::from_static("gpt-4o"));
    ctx.insert(RequestMetadata {
        intake: IntakeRequestMetadata {
            app: Some("codex".to_string()),
            task: Some("developer-session".to_string()),
            ..IntakeRequestMetadata::default()
        },
        ..RequestMetadata::default()
    });
    ctx.insert(IntakeRequestState {
        started_at_ms: 1_700_000_000_000,
        inbound_format: ChatRequestType::OpenAiResponses,
        session_id: None,
        skip: false,
        request_snapshot: Some(request.clone()),
    });
    let payload_ctx = switchyard_components::intake::IntakePayloadContext::from_proxy_context(
        &ctx,
        Some(1_700_000_001_840),
    );

    let payload = builder.build(
        &payload_ctx,
        &request,
        &completion("chatcmpl-switchyard-stream", "hello"),
        true,
    )?;

    assert_eq!(
        payload["data"]["request"]["messages"][0]["content"],
        "say hi"
    );
    assert_eq!(
        payload["data"]["request"]["switchyard"]["inbound_format"],
        "openai_responses"
    );
    assert_eq!(payload["data"]["request"]["switchyard"]["stream"], true);
    assert_eq!(payload["context"]["app"], "default/codex");
    assert_eq!(payload["context"]["task"], "developer-session");
    assert_eq!(payload["usage"]["model"], "gpt-4o");
    assert_eq!(payload["usage"]["latency_ms"], 1840);
    assert!(payload.get("external_id").is_none());
    assert!(payload["data"]["response"].get("switchyard").is_none());
    Ok(())
}

// Usage payloads should include timing, token counts, and known-model costs.
#[test]
fn payload_usage_block_carries_timing_tokens_and_known_model_cost() -> Result<()> {
    let builder = IntakePayloadBuilder::new(IntakeSinkConfig {
        workspace: Some("default".to_string()),
        ..IntakeSinkConfig::default()
    });
    let request = openai_chat_request("openai/openai/gpt-5.2");
    let mut ctx = ProxyContext::new();
    record_backend_selection(&mut ctx, ModelId::from_static("openai/openai/gpt-5.2"));
    ctx.insert(IntakeRequestState {
        started_at_ms: 1_700_000_000_000,
        inbound_format: ChatRequestType::OpenAiChat,
        session_id: None,
        skip: false,
        request_snapshot: Some(request.clone()),
    });
    let payload_ctx = switchyard_components::intake::IntakePayloadContext::from_proxy_context(
        &ctx,
        Some(1_700_000_001_840),
    );

    let payload = builder.build(
        &payload_ctx,
        &request,
        &completion_with_usage(
            "chatcmpl-test",
            "openai/openai/gpt-5.2",
            "hello",
            Some(json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})),
        ),
        false,
    )?;

    assert_eq!(payload["usage"]["model"], "openai/openai/gpt-5.2");
    assert_eq!(payload["usage"]["started_at"], "2023-11-14T22:13:20+00:00");
    assert_eq!(
        payload["usage"]["ended_at"],
        "2023-11-14T22:13:21.840000+00:00"
    );
    assert_eq!(payload["usage"]["latency_ms"], 1840);
    assert_eq!(payload["usage"]["input_tokens"], 10);
    assert_eq!(payload["usage"]["output_tokens"], 5);
    assert_eq!(payload["usage"]["cost_input_usd"], json!(0.000018));
    assert_eq!(payload["usage"]["cost_output_usd"], json!(0.00007));
    assert_eq!(payload["usage"]["cost_usd"], json!(0.000088));
    let request_switchyard = &payload["data"]["request"]["switchyard"];
    assert!(request_switchyard.get("served_model").is_none());
    assert!(request_switchyard.get("started_at_ms").is_none());
    assert!(request_switchyard.get("ended_at_ms").is_none());
    assert!(request_switchyard.get("duration_ms").is_none());
    assert_eq!(request_switchyard["stream"], false);
    assert_eq!(request_switchyard["inbound_format"], "openai_chat");
    assert_eq!(request_switchyard["version"], expected_switchyard_version());
    assert!(payload["data"]["response"].get("switchyard").is_none());
    Ok(())
}

// Random routing decisions should survive into intake routing metadata.
#[test]
fn payload_carries_random_routing_metadata_from_typed_context() -> Result<()> {
    let builder = IntakePayloadBuilder::new(IntakeSinkConfig::default());
    let request = openai_chat_request("client-model");
    let mut ctx = ProxyContext::new();
    record_backend_selection(&mut ctx, ModelId::from_static("weak-model"));
    ctx.insert(RandomRoutingDecision {
        tier: RandomRoutingTier::Weak,
        selected_target: LlmTargetId::from_static("weak"),
        selected_model: ModelId::from_static("weak-model"),
        original_model: Some("client-model".to_string()),
        strong_probability: 0.5,
        draw: 0.75,
    });
    ctx.insert(IntakeRequestState {
        started_at_ms: 1_700_000_000_000,
        inbound_format: ChatRequestType::OpenAiChat,
        session_id: None,
        skip: false,
        request_snapshot: Some(request.clone()),
    });
    let payload_ctx =
        switchyard_components::intake::IntakePayloadContext::from_proxy_context(&ctx, None);

    let payload = builder.build(
        &payload_ctx,
        &request,
        &completion_with_usage("chatcmpl-test", "weak-model", "hello", None),
        false,
    )?;

    let routing = &payload["data"]["request"]["switchyard"]["routing"];
    assert_eq!(routing["router_type"], "random");
    assert_eq!(routing["routed_to"], "weak");
    Ok(())
}

// Generic stats route labels fill the routing payload when no router decision exists.
#[test]
fn payload_carries_custom_route_label_when_no_random_decision_exists() -> Result<()> {
    let builder = IntakePayloadBuilder::new(IntakeSinkConfig::default());
    let request = openai_chat_request("client-model");
    let mut ctx = ProxyContext::new();
    ctx.insert(StatsRouteLabel::new("plugin-tier"));
    ctx.insert(IntakeRequestState {
        started_at_ms: 1_700_000_000_000,
        inbound_format: ChatRequestType::OpenAiChat,
        session_id: None,
        skip: false,
        request_snapshot: Some(request.clone()),
    });
    let payload_ctx =
        switchyard_components::intake::IntakePayloadContext::from_proxy_context(&ctx, None);

    let payload = builder.build(
        &payload_ctx,
        &request,
        &completion_with_usage("chatcmpl-test", "plugin-model", "hello", None),
        false,
    )?;

    let routing = &payload["data"]["request"]["switchyard"]["routing"];
    assert_eq!(routing["router_type"], "custom");
    assert_eq!(routing["routed_to"], "plugin-tier");
    Ok(())
}

// Unknown models still report token usage but do not invent prices.
#[test]
fn payload_usage_omits_cost_for_unknown_model_even_with_tokens() -> Result<()> {
    let builder = IntakePayloadBuilder::new(IntakeSinkConfig {
        workspace: Some("default".to_string()),
        ..IntakeSinkConfig::default()
    });
    let request = openai_chat_request("made-up-model");
    let mut ctx = ProxyContext::new();
    record_backend_selection(&mut ctx, ModelId::from_static("made-up-model"));
    ctx.insert(IntakeRequestState {
        started_at_ms: 1_700_000_000_000,
        inbound_format: ChatRequestType::OpenAiChat,
        session_id: None,
        skip: false,
        request_snapshot: Some(request.clone()),
    });
    let payload_ctx =
        switchyard_components::intake::IntakePayloadContext::from_proxy_context(&ctx, None);

    let payload = builder.build(
        &payload_ctx,
        &request,
        &completion_with_usage(
            "chatcmpl-test",
            "made-up-model",
            "hello",
            Some(json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})),
        ),
        false,
    )?;

    assert_eq!(payload["usage"]["model"], "made-up-model");
    assert_eq!(payload["usage"]["input_tokens"], 10);
    assert_eq!(payload["usage"]["output_tokens"], 5);
    assert_eq!(payload["usage"]["cost_usd"], Value::Null);
    assert_eq!(payload["usage"]["cost_input_usd"], Value::Null);
    assert_eq!(payload["usage"]["cost_output_usd"], Value::Null);
    Ok(())
}

// Known models without token usage should not produce partial cost estimates.
#[test]
fn payload_usage_omits_cost_when_tokens_are_missing_for_known_model() -> Result<()> {
    let builder = IntakePayloadBuilder::new(IntakeSinkConfig {
        workspace: Some("default".to_string()),
        ..IntakeSinkConfig::default()
    });
    let request = openai_chat_request("openai/openai/gpt-5.2");
    let mut ctx = ProxyContext::new();
    record_backend_selection(&mut ctx, ModelId::from_static("openai/openai/gpt-5.2"));
    ctx.insert(IntakeRequestState {
        started_at_ms: 1_700_000_000_000,
        inbound_format: ChatRequestType::OpenAiChat,
        session_id: None,
        skip: false,
        request_snapshot: Some(request.clone()),
    });
    let payload_ctx =
        switchyard_components::intake::IntakePayloadContext::from_proxy_context(&ctx, None);

    let payload = builder.build(
        &payload_ctx,
        &request,
        &completion_with_usage("chatcmpl-test", "openai/openai/gpt-5.2", "hello", None),
        false,
    )?;

    assert_eq!(payload["usage"]["model"], "openai/openai/gpt-5.2");
    assert_eq!(payload["usage"]["input_tokens"], Value::Null);
    assert_eq!(payload["usage"]["output_tokens"], Value::Null);
    assert_eq!(payload["usage"]["cost_usd"], Value::Null);
    assert_eq!(payload["usage"]["cost_input_usd"], Value::Null);
    assert_eq!(payload["usage"]["cost_output_usd"], Value::Null);
    Ok(())
}

// Missing backend selection should be represented as null, not as the request model.
#[test]
fn payload_usage_uses_null_model_when_served_model_is_missing() -> Result<()> {
    let builder = IntakePayloadBuilder::new(IntakeSinkConfig {
        workspace: Some("default".to_string()),
        ..IntakeSinkConfig::default()
    });
    let request = openai_chat_request("openai/openai/gpt-5.2");
    let mut ctx = ProxyContext::new();
    ctx.insert(IntakeRequestState {
        started_at_ms: 1_700_000_000_000,
        inbound_format: ChatRequestType::OpenAiChat,
        session_id: None,
        skip: false,
        request_snapshot: Some(request.clone()),
    });
    let payload_ctx =
        switchyard_components::intake::IntakePayloadContext::from_proxy_context(&ctx, None);

    let payload = builder.build(
        &payload_ctx,
        &request,
        &completion_with_usage(
            "chatcmpl-test",
            "openai/openai/gpt-5.2",
            "hello",
            Some(json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})),
        ),
        false,
    )?;

    assert_eq!(payload["usage"]["model"], Value::Null);
    assert!(payload["data"]["request"]["switchyard"]
        .get("served_model")
        .is_none());
    Ok(())
}
