// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Intake payload construction.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};
use switchyard_core::{
    ChatRequest, ChatRequestType, ChatResponse, ChatResponseType, ProxyContext, Result,
    StreamEvent, SwitchyardError,
};
use switchyard_translation::{TranslationEngine, TranslationPolicy, WireFormat};

use crate::intake::config::IntakeSinkConfig;
use crate::intake::context::{IntakeRequestState, RequestMetadata};
use crate::recipes::RandomRoutingDecision;
use crate::stats::{estimate_model_cost, has_model_price, StatsRouteLabel};
use crate::telemetry::switchyard_version;

pub const UNKNOWN_MODEL: &str = "unknown";
pub const SYNTHETIC_STREAM_RESPONSE_IDS: &[&str] = &[
    "chatcmpl-intake-stream",
    "chatcmpl-switchyard-stream",
    "msg_switchyard_stream",
    "resp_switchyard_stream",
];

#[derive(Clone, Debug)]
pub struct IntakePayloadContext {
    pub request_metadata: RequestMetadata,
    pub started_at_ms: Option<i64>,
    pub inbound_format: Option<ChatRequestType>,
    pub session_id: Option<String>,
    pub request_snapshot: Option<ChatRequest>,
    pub served_model: Option<String>,
    pub routing: Option<IntakeRoutingMetadata>,
    pub ended_at_ms: Option<i64>,
}

impl IntakePayloadContext {
    pub fn from_proxy_context(ctx: &ProxyContext, ended_at_ms: Option<i64>) -> Self {
        let request_state = ctx.get::<IntakeRequestState>();
        Self {
            request_metadata: ctx.get::<RequestMetadata>().cloned().unwrap_or_default(),
            started_at_ms: request_state.map(|state| state.started_at_ms),
            inbound_format: request_state.map(|state| state.inbound_format),
            session_id: request_state.and_then(|state| state.session_id.clone()),
            request_snapshot: request_state.and_then(|state| state.request_snapshot.clone()),
            served_model: ctx
                .selected_model
                .as_ref()
                .map(|model| model.as_str().to_string())
                .filter(|model| !model.is_empty()),
            routing: routing_from_context(ctx),
            ended_at_ms,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntakeRoutingMetadata {
    pub router_type: String,
    pub routed_to: String,
}

#[derive(Clone)]
pub struct IntakePayloadBuilder {
    config: IntakeSinkConfig,
    translation: Arc<TranslationEngine>,
    policy: TranslationPolicy,
}

impl IntakePayloadBuilder {
    pub fn new(config: IntakeSinkConfig) -> Self {
        Self {
            config,
            translation: Arc::new(TranslationEngine::default()),
            policy: TranslationPolicy::default(),
        }
    }

    pub fn config(&self) -> &IntakeSinkConfig {
        &self.config
    }

    pub fn request_from_state<'a>(&self, ctx: &'a IntakePayloadContext) -> Result<&'a ChatRequest> {
        ctx.request_snapshot.as_ref().ok_or_else(|| {
            SwitchyardError::Processor("missing intake request snapshot in context".to_string())
        })
    }

    pub fn build(
        &self,
        ctx: &IntakePayloadContext,
        request_snapshot: &ChatRequest,
        response: &ChatResponse,
        stream: bool,
    ) -> Result<Value> {
        let openai_request = self.translate_request_to_openai(request_snapshot)?;
        let openai_response = self.translate_response_to_openai(response)?;
        self.build_from_openai(ctx, openai_request, openai_response, stream)
    }

    pub fn build_from_openai_response_body(
        &self,
        ctx: &IntakePayloadContext,
        request_snapshot: &ChatRequest,
        openai_response: Value,
        stream: bool,
    ) -> Result<Value> {
        let openai_request = self.translate_request_to_openai(request_snapshot)?;
        self.build_from_openai(ctx, openai_request, openai_response, stream)
    }

    fn build_from_openai(
        &self,
        ctx: &IntakePayloadContext,
        openai_request: Value,
        openai_response: Value,
        stream: bool,
    ) -> Result<Value> {
        let started_at_ms = ctx.started_at_ms;
        let ended_at_ms = ctx.ended_at_ms;
        let latency_ms = started_at_ms
            .zip(ended_at_ms)
            .map(|(started, ended)| ended - started);
        let mut request_entry = object_from_value(openai_request, "OpenAI intake request")?;
        request_entry.insert(
            "switchyard".to_string(),
            Value::Object(self.switchyard_request_metadata(ctx, stream)),
        );
        let response_entry = object_from_value(openai_response, "OpenAI intake response")?;
        let usage_entry = self.usage(ctx, &response_entry, started_at_ms, ended_at_ms, latency_ms);
        let external_id = response_external_id(&response_entry);

        let session_id = ctx
            .session_id
            .clone()
            .filter(|session_id| !session_id.is_empty());
        let created_at = created_at_iso(started_at_ms, ended_at_ms);

        let mut payload = Map::new();
        payload.insert(
            "data".to_string(),
            json!({
                "request": Value::Object(request_entry),
                "response": Value::Object(response_entry),
            }),
        );
        payload.insert(
            "context".to_string(),
            json!({
                "app": self.context_app(ctx),
                "task": self.task_name(ctx),
                "thread_id": session_id,
                "user_id": self.config.user_id,
                "session_id": session_id,
                "created_at": created_at,
            }),
        );
        payload.insert("usage".to_string(), Value::Object(usage_entry));
        if let Some(external_id) = external_id {
            payload.insert("external_id".to_string(), Value::String(external_id));
        }
        Ok(Value::Object(payload))
    }

    fn translate_request_to_openai(&self, request: &ChatRequest) -> Result<Value> {
        match request.request_type() {
            ChatRequestType::OpenAiChat => Ok(request.body().clone()),
            source => self
                .translation
                .translate_request(
                    request_wire_format(source),
                    WireFormat::OpenAiChat,
                    request.body(),
                    &self.policy,
                )
                .map(|output| output.body)
                .map_err(|error| {
                    SwitchyardError::Processor(format!(
                        "failed to translate intake request to OpenAI Chat: {error}"
                    ))
                }),
        }
    }

    fn translate_response_to_openai(&self, response: &ChatResponse) -> Result<Value> {
        let Some(body) = response.body() else {
            return Err(SwitchyardError::Processor(
                "intake payload builder requires a buffered response".to_string(),
            ));
        };
        match response.response_type() {
            ChatResponseType::OpenAiCompletion => Ok(body.clone()),
            ChatResponseType::OpenAiResponsesCompletion => self
                .translation
                .translate_response(
                    WireFormat::OpenAiResponses,
                    WireFormat::OpenAiChat,
                    body,
                    &self.policy,
                )
                .map(|output| output.body)
                .map_err(|error| {
                    SwitchyardError::Processor(format!(
                        "failed to translate Responses intake response to OpenAI Chat: {error}"
                    ))
                }),
            ChatResponseType::AnthropicCompletion => self
                .translation
                .translate_response(
                    WireFormat::AnthropicMessages,
                    WireFormat::OpenAiChat,
                    body,
                    &self.policy,
                )
                .map(|output| output.body)
                .map_err(|error| {
                    SwitchyardError::Processor(format!(
                        "failed to translate Anthropic intake response to OpenAI Chat: {error}"
                    ))
                }),
            ChatResponseType::OpenAiStream
            | ChatResponseType::OpenAiResponsesStream
            | ChatResponseType::AnthropicStream => Err(SwitchyardError::Processor(
                "intake payload builder requires a buffered response".to_string(),
            )),
        }
    }

    fn switchyard_request_metadata(
        &self,
        ctx: &IntakePayloadContext,
        stream: bool,
    ) -> Map<String, Value> {
        let mut metadata = Map::new();
        metadata.insert("version".to_string(), Value::String(switchyard_version()));
        metadata.insert(
            "inbound_format".to_string(),
            ctx.inbound_format
                .map(|request_type| Value::String(request_type_value(request_type).to_string()))
                .unwrap_or(Value::Null),
        );
        metadata.insert("stream".to_string(), Value::Bool(stream));
        if let Some(routing) = &ctx.routing {
            metadata.insert(
                "routing".to_string(),
                json!({
                    "router_type": routing.router_type.as_str(),
                    "routed_to": routing.routed_to.as_str(),
                }),
            );
        }
        metadata
    }

    fn usage(
        &self,
        ctx: &IntakePayloadContext,
        openai_response: &Map<String, Value>,
        started_at_ms: Option<i64>,
        ended_at_ms: Option<i64>,
        latency_ms: Option<i64>,
    ) -> Map<String, Value> {
        let usage = openai_response.get("usage").and_then(Value::as_object);
        let input_tokens = usage.and_then(|usage| coerce_i64(usage.get("prompt_tokens")));
        let output_tokens = usage.and_then(|usage| coerce_i64(usage.get("completion_tokens")));
        let prompt_details = usage
            .and_then(|usage| usage.get("prompt_tokens_details"))
            .and_then(Value::as_object);
        let cached_tokens =
            prompt_details.and_then(|details| coerce_i64(details.get("cached_tokens")));
        let cache_creation_tokens = prompt_details
            .and_then(|details| coerce_i64(details.get("cache_creation_tokens")))
            .unwrap_or(0);

        let served_model = ctx.served_model.as_deref().unwrap_or(UNKNOWN_MODEL);
        let has_token_usage = input_tokens.is_some() || output_tokens.is_some();
        let cost =
            (served_model != UNKNOWN_MODEL && has_model_price(served_model) && has_token_usage)
                .then(|| {
                    estimate_model_cost(
                        served_model,
                        input_tokens.unwrap_or(0).max(0) as u64,
                        output_tokens.unwrap_or(0).max(0) as u64,
                        cached_tokens.unwrap_or(0).max(0) as u64,
                        cache_creation_tokens.max(0) as u64,
                    )
                });

        let mut block = Map::new();
        block.insert(
            "model".to_string(),
            if served_model == UNKNOWN_MODEL {
                Value::Null
            } else {
                Value::String(served_model.to_string())
            },
        );
        block.insert("started_at".to_string(), iso_value(started_at_ms));
        block.insert("ended_at".to_string(), iso_value(ended_at_ms));
        block.insert("latency_ms".to_string(), i64_value(latency_ms));
        block.insert(
            "cost_usd".to_string(),
            cost.map(|cost| json!(cost.total_cost))
                .unwrap_or(Value::Null),
        );
        block.insert(
            "cost_input_usd".to_string(),
            cost.map(|cost| json!(cost.input_cost))
                .unwrap_or(Value::Null),
        );
        block.insert(
            "cost_output_usd".to_string(),
            cost.map(|cost| json!(cost.output_cost))
                .unwrap_or(Value::Null),
        );
        block.insert("input_tokens".to_string(), i64_value(input_tokens));
        block.insert("output_tokens".to_string(), i64_value(output_tokens));
        block.insert("cached_tokens".to_string(), i64_value(cached_tokens));
        block
    }

    fn context_app(&self, ctx: &IntakePayloadContext) -> String {
        let app = ctx
            .request_metadata
            .intake
            .app
            .as_deref()
            .unwrap_or("switchyard");
        if app.contains('/') {
            app.to_string()
        } else {
            format!("{}/{}", self.config.workspace_or_default(), app)
        }
    }

    fn task_name(&self, ctx: &IntakePayloadContext) -> String {
        ctx.request_metadata
            .intake
            .task
            .clone()
            .unwrap_or_else(|| "chat".to_string())
    }
}

pub fn now_millis() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => {
            let millis = duration.as_millis();
            if millis > i64::MAX as u128 {
                i64::MAX
            } else {
                millis as i64
            }
        }
        Err(_) => 0,
    }
}

pub fn request_type_value(request_type: ChatRequestType) -> &'static str {
    match request_type {
        ChatRequestType::OpenAiChat => "openai_chat",
        ChatRequestType::OpenAiResponses => "openai_responses",
        ChatRequestType::Anthropic => "anthropic",
    }
}

#[derive(Clone, Copy, Debug)]
pub enum IntakeStreamFormat {
    OpenAiChat,
    OpenAiResponses,
    Anthropic,
}

pub enum IntakeStreamCapture {
    OpenAiChat(OpenAiChatStreamCapture),
    OpenAiResponses(ResponsesStreamCapture),
    Anthropic(AnthropicStreamCapture),
}

impl IntakeStreamCapture {
    pub fn new(format: IntakeStreamFormat, served_model: Option<&str>) -> Self {
        match format {
            IntakeStreamFormat::OpenAiChat => {
                Self::OpenAiChat(OpenAiChatStreamCapture::new(served_model))
            }
            IntakeStreamFormat::OpenAiResponses => {
                Self::OpenAiResponses(ResponsesStreamCapture::new(served_model))
            }
            IntakeStreamFormat::Anthropic => {
                Self::Anthropic(AnthropicStreamCapture::new(served_model))
            }
        }
    }

    pub fn observe(&mut self, event: &StreamEvent) {
        match self {
            Self::OpenAiChat(capture) => capture.observe(event),
            Self::OpenAiResponses(capture) => capture.observe(event),
            Self::Anthropic(capture) => capture.observe(event),
        }
    }

    pub fn finish(self) -> Result<Value> {
        match self {
            Self::OpenAiChat(capture) => Ok(capture.finish()),
            Self::OpenAiResponses(capture) => capture.finish(),
            Self::Anthropic(capture) => Ok(capture.finish()),
        }
    }
}

pub fn openai_chat_response_from_stream(
    events: &[StreamEvent],
    served_model: Option<&str>,
) -> Value {
    let mut capture = OpenAiChatStreamCapture::new(served_model);
    for event in events {
        capture.observe(event);
    }
    capture.finish()
}

pub fn anthropic_response_from_stream(events: &[StreamEvent], served_model: Option<&str>) -> Value {
    let mut capture = AnthropicStreamCapture::new(served_model);
    for event in events {
        capture.observe(event);
    }
    capture.finish()
}

pub fn responses_response_from_stream(
    events: &[StreamEvent],
    served_model: Option<&str>,
) -> Result<Value> {
    let mut capture = ResponsesStreamCapture::new(served_model);
    for event in events {
        capture.observe(event);
    }
    capture.finish()
}

pub struct ResponsesStreamCapture {
    served_model: Option<String>,
    response_id: Option<String>,
    created_at: Option<f64>,
    content: String,
    tool_calls: BTreeMap<usize, ResponsesToolCallState>,
    usage: Option<Value>,
    completed_response: Option<Value>,
}

impl ResponsesStreamCapture {
    fn new(served_model: Option<&str>) -> Self {
        Self {
            served_model: served_model.map(str::to_string),
            response_id: None,
            created_at: None,
            content: String::new(),
            tool_calls: BTreeMap::new(),
            usage: None,
            completed_response: None,
        }
    }

    fn observe(&mut self, event: &StreamEvent) {
        let StreamEvent::Json(value) = event else {
            return;
        };
        if let Some(response) = value
            .get("response")
            .filter(|response| response.is_object())
        {
            self.capture_response_metadata(response);
        }

        match value.get("type").and_then(Value::as_str) {
            Some("response.output_text.delta") => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    self.content.push_str(delta);
                }
            }
            Some("response.output_item.added" | "response.output_item.done") => {
                self.merge_output_item(
                    value.get("item"),
                    coerce_usize(value.get("output_index")).unwrap_or(0),
                );
            }
            Some("response.function_call_arguments.delta") => {
                let tool_call = self
                    .tool_calls
                    .entry(coerce_usize(value.get("output_index")).unwrap_or(0))
                    .or_default();
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    tool_call.arguments.push_str(delta);
                }
            }
            Some("response.completed") => {
                if let Some(response) = value.get("response").cloned() {
                    self.completed_response = Some(response);
                }
            }
            _ => {}
        }
    }

    fn capture_response_metadata(&mut self, response: &Value) {
        if let Some(response_id) = response.get("id").and_then(Value::as_str) {
            self.response_id = Some(response_id.to_string());
        }
        if let Some(model) = response.get("model").and_then(Value::as_str) {
            self.served_model = Some(model.to_string());
        }
        if let Some(created_at) = response
            .get("created_at")
            .or_else(|| response.get("created"))
            .and_then(Value::as_f64)
        {
            self.created_at = Some(created_at);
        }
        if let Some(usage) = response.get("usage").filter(|usage| usage.is_object()) {
            self.usage = Some(usage.clone());
        }
    }

    fn merge_output_item(&mut self, item: Option<&Value>, output_index: usize) {
        let Some(item) = item.and_then(Value::as_object) else {
            return;
        };
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                let text = extract_responses_message_text(item.get("content"));
                if !text.is_empty() && self.content.is_empty() {
                    self.content = text;
                }
            }
            Some("function_call") => {
                let tool_call = self.tool_calls.entry(output_index).or_default();
                if let Some(id) = item
                    .get("id")
                    .or_else(|| item.get("call_id"))
                    .and_then(Value::as_str)
                {
                    tool_call.id = Some(id.to_string());
                }
                if let Some(call_id) = item.get("call_id").and_then(Value::as_str) {
                    tool_call.call_id = Some(call_id.to_string());
                }
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    tool_call.name = Some(name.to_string());
                }
                if let Some(arguments) = item.get("arguments").and_then(Value::as_str) {
                    tool_call.arguments = arguments.to_string();
                }
            }
            _ => {}
        }
    }

    fn finish(self) -> Result<Value> {
        let response =
            self.completed_response.unwrap_or_else(|| {
                let mut output = Vec::new();
                if !self.content.is_empty() {
                    output.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": self.content}],
                    }));
                }
                output.extend(self.tool_calls.into_iter().enumerate().filter_map(
                    |(fallback_index, (_, call))| call.into_response_item(fallback_index),
                ));
                let mut response = json!({
                    "id": self.response_id.unwrap_or_else(|| "resp_switchyard_stream".to_string()),
                    "object": "response",
                    "created_at": self.created_at.unwrap_or(0.0),
                    "status": "completed",
                    "model": self.served_model.unwrap_or_else(|| UNKNOWN_MODEL.to_string()),
                    "output": output,
                    "parallel_tool_calls": false,
                    "tool_choice": "auto",
                    "tools": [],
                });
                if let (Value::Object(object), Some(usage)) = (&mut response, self.usage) {
                    object.insert("usage".to_string(), usage);
                }
                response
            });

        TranslationEngine::default()
            .translate_response(
                WireFormat::OpenAiResponses,
                WireFormat::OpenAiChat,
                &response,
                &TranslationPolicy::default(),
            )
            .map(|output| output.body)
            .map_err(|error| {
                SwitchyardError::Processor(format!(
                    "failed to translate Responses stream for intake: {error}"
                ))
            })
    }
}

#[derive(Default)]
struct ResponsesToolCallState {
    id: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl ResponsesToolCallState {
    fn into_response_item(self, fallback_index: usize) -> Option<Value> {
        (self.name.is_some() || !self.arguments.is_empty()).then(|| {
            let id = self
                .id
                .or_else(|| self.call_id.clone())
                .unwrap_or_else(|| format!("fc_switchyard_{fallback_index}"));
            json!({
                "type": "function_call",
                "id": id,
                "call_id": self.call_id.unwrap_or_else(|| format!("fc_switchyard_{fallback_index}")),
                "name": self.name.unwrap_or_default(),
                "arguments": self.arguments,
                "status": "completed",
            })
        })
    }
}

fn request_wire_format(request_type: ChatRequestType) -> WireFormat {
    match request_type {
        ChatRequestType::OpenAiChat => WireFormat::OpenAiChat,
        ChatRequestType::OpenAiResponses => WireFormat::OpenAiResponses,
        ChatRequestType::Anthropic => WireFormat::AnthropicMessages,
    }
}

fn object_from_value(value: Value, label: &str) -> Result<Map<String, Value>> {
    match value {
        Value::Object(object) => Ok(object),
        other => Err(SwitchyardError::Processor(format!(
            "{label} must be a JSON object, got {other:?}"
        ))),
    }
}

fn response_external_id(openai_response: &Map<String, Value>) -> Option<String> {
    let response_id = openai_response.get("id").and_then(Value::as_str)?;
    if response_id.is_empty() || SYNTHETIC_STREAM_RESPONSE_IDS.contains(&response_id) {
        None
    } else {
        Some(response_id.to_string())
    }
}

fn routing_from_context(ctx: &ProxyContext) -> Option<IntakeRoutingMetadata> {
    if let Some(decision) = ctx.get::<RandomRoutingDecision>() {
        return Some(IntakeRoutingMetadata {
            router_type: "random".to_string(),
            routed_to: decision.tier.as_str().to_string(),
        });
    }
    ctx.get::<StatsRouteLabel>()
        .map(|label| label.0.trim())
        .filter(|label| !label.is_empty())
        .map(|label| IntakeRoutingMetadata {
            router_type: "custom".to_string(),
            routed_to: label.to_string(),
        })
}

fn coerce_i64(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Bool(value)) => Some(i64::from(*value)),
        Some(Value::Number(value)) => value
            .as_i64()
            .or_else(|| value.as_u64().and_then(|value| i64::try_from(value).ok()))
            .or_else(|| value.as_f64().map(|value| value as i64)),
        _ => None,
    }
}

fn coerce_usize(value: Option<&Value>) -> Option<usize> {
    value
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn json_argument_string(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Object(_)) => value
            .and_then(|value| serde_json::to_string(value).ok())
            .unwrap_or_default(),
        _ => String::new(),
    }
}

fn extract_responses_message_text(content: Option<&Value>) -> String {
    let Some(parts) = content.and_then(Value::as_array) else {
        return String::new();
    };
    let mut text = String::new();
    for part in parts {
        let Some(part) = part.as_object() else {
            continue;
        };
        if !matches!(
            part.get("type").and_then(Value::as_str),
            Some("output_text" | "text")
        ) {
            continue;
        }
        if let Some(part_text) = part.get("text").and_then(Value::as_str) {
            text.push_str(part_text);
        }
    }
    text
}

fn default_openai_finish_reason(has_tools: bool) -> Value {
    Value::String(if has_tools { "tool_calls" } else { "stop" }.to_string())
}

fn anthropic_stop_reason_to_openai(reason: Value) -> Value {
    let Some(reason) = reason.as_str() else {
        return reason;
    };
    Value::String(
        match reason {
            "tool_use" => "tool_calls",
            "end_turn" => "stop",
            "max_tokens" => "length",
            other => other,
        }
        .to_string(),
    )
}

fn i64_value(value: Option<i64>) -> Value {
    value.map(Value::from).unwrap_or(Value::Null)
}

fn iso_value(value_ms: Option<i64>) -> Value {
    value_ms
        .map(ms_to_iso)
        .map(Value::String)
        .unwrap_or(Value::Null)
}

fn created_at_iso(started_at_ms: Option<i64>, ended_at_ms: Option<i64>) -> String {
    started_at_ms
        .or(ended_at_ms)
        .map(ms_to_iso)
        .unwrap_or_else(|| ms_to_iso(now_millis()))
}

fn ms_to_iso(value_ms: i64) -> String {
    let seconds = value_ms.div_euclid(1000);
    let millis = value_ms.rem_euclid(1000);
    let days = seconds.div_euclid(86_400);
    let seconds_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = seconds_of_day / 3600;
    let minute = seconds_of_day % 3600 / 60;
    let second = seconds_of_day % 60;
    if millis == 0 {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}+00:00")
    } else {
        format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}000+00:00"
        )
    }
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}

pub struct OpenAiChatStreamCapture {
    served_model: Option<String>,
    id: Option<String>,
    model: Option<String>,
    created: Option<i64>,
    content: String,
    reasoning_content: String,
    tool_calls: Vec<OpenAiToolCallState>,
    finish_reason: Option<Value>,
    usage: Option<Value>,
}

impl OpenAiChatStreamCapture {
    fn new(served_model: Option<&str>) -> Self {
        Self {
            served_model: served_model.map(str::to_string),
            id: None,
            model: None,
            created: None,
            content: String::new(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            finish_reason: None,
            usage: None,
        }
    }

    fn observe(&mut self, event: &StreamEvent) {
        let StreamEvent::Json(value) = event else {
            return;
        };
        if self.id.is_none() {
            self.id = value.get("id").and_then(Value::as_str).map(str::to_string);
        }
        if self.model.is_none() {
            self.model = value
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        if self.created.is_none() {
            self.created = value.get("created").and_then(Value::as_i64);
        }
        if let Some(usage) = value.get("usage").filter(|usage| usage.is_object()) {
            self.usage = Some(usage.clone());
        }
        let Some(choice) = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
        else {
            return;
        };
        if let Some(delta) = choice
            .get("delta")
            .and_then(|delta| delta.get("content"))
            .and_then(Value::as_str)
        {
            self.content.push_str(delta);
        }
        for reasoning_key in ["reasoning_content", "reasoning"] {
            if let Some(reasoning) = choice
                .get("delta")
                .and_then(|delta| delta.get(reasoning_key))
                .and_then(Value::as_str)
            {
                self.reasoning_content.push_str(reasoning);
            }
        }
        if let Some(tool_calls) = choice
            .get("delta")
            .and_then(|delta| delta.get("tool_calls"))
            .and_then(Value::as_array)
        {
            for tool_call in tool_calls {
                self.merge_tool_call(tool_call);
            }
        }
        if let Some(reason) = choice
            .get("finish_reason")
            .filter(|reason| !reason.is_null())
        {
            self.finish_reason = Some(reason.clone());
        }
    }

    fn merge_tool_call(&mut self, tool_call: &Value) {
        let index = tool_call
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|index| usize::try_from(index).ok())
            .unwrap_or(self.tool_calls.len());
        while self.tool_calls.len() <= index {
            self.tool_calls.push(OpenAiToolCallState::default());
        }
        let existing = &mut self.tool_calls[index];
        if let Some(id) = tool_call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        {
            existing.id = Some(id.to_string());
        }
        let Some(function) = tool_call.get("function").and_then(Value::as_object) else {
            return;
        };
        if let Some(name) = function
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
        {
            existing.name = Some(name.to_string());
        }
        if let Some(arguments) = function
            .get("arguments")
            .and_then(Value::as_str)
            .filter(|arguments| !arguments.is_empty())
        {
            existing.arguments.push_str(arguments);
        }
    }

    fn finish(self) -> Value {
        let has_tool_calls = self.tool_calls.iter().any(OpenAiToolCallState::has_payload);
        let content = if self.content.is_empty() {
            Value::Null
        } else {
            Value::String(self.content)
        };
        let mut message = json!({
            "role": "assistant",
            "content": content,
        });
        if !self.reasoning_content.is_empty() {
            if let Value::Object(object) = &mut message {
                object.insert(
                    "reasoning_content".to_string(),
                    Value::String(self.reasoning_content),
                );
            }
        }
        if has_tool_calls {
            if let Value::Object(object) = &mut message {
                object.insert(
                    "tool_calls".to_string(),
                    Value::Array(
                        self.tool_calls
                            .into_iter()
                            .enumerate()
                            .filter_map(|(index, tool_call)| tool_call.into_openai(index))
                            .collect(),
                    ),
                );
            }
        }
        let mut response = json!({
            "id": self.id.unwrap_or_else(|| "chatcmpl-switchyard-stream".to_string()),
            "object": "chat.completion",
            "created": self.created.unwrap_or(0),
            "model": self
                .model
                .or(self.served_model)
                .unwrap_or_else(|| UNKNOWN_MODEL.to_string()),
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": self
                    .finish_reason
                    .unwrap_or_else(|| default_openai_finish_reason(has_tool_calls)),
            }],
        });
        if let Some(usage) = self.usage {
            if let Value::Object(object) = &mut response {
                object.insert("usage".to_string(), usage);
            }
        }
        response
    }
}

#[derive(Default)]
struct OpenAiToolCallState {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl OpenAiToolCallState {
    fn has_payload(&self) -> bool {
        self.id.is_some() || self.name.is_some() || !self.arguments.is_empty()
    }

    fn into_openai(self, index: usize) -> Option<Value> {
        self.has_payload().then(|| {
            json!({
                "id": self.id.unwrap_or_else(|| format!("call_switchyard_{index}")),
                "type": "function",
                "function": {
                    "name": self.name.unwrap_or_default(),
                    "arguments": self.arguments,
                },
            })
        })
    }
}

pub struct AnthropicStreamCapture {
    served_model: Option<String>,
    id: Option<String>,
    model: Option<String>,
    content_blocks: BTreeMap<usize, AnthropicContentBlockState>,
    input_tokens: i64,
    output_tokens: i64,
    cache_read_input_tokens: i64,
    cache_creation_input_tokens: i64,
    stop_reason: Option<Value>,
    saw_usage: bool,
}

impl AnthropicStreamCapture {
    fn new(served_model: Option<&str>) -> Self {
        Self {
            served_model: served_model.map(str::to_string),
            id: None,
            model: None,
            content_blocks: BTreeMap::new(),
            input_tokens: 0,
            output_tokens: 0,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
            stop_reason: None,
            saw_usage: false,
        }
    }

    fn observe(&mut self, event: &StreamEvent) {
        let StreamEvent::Json(value) = event else {
            return;
        };
        match value.get("type").and_then(Value::as_str) {
            Some("message_start") => {
                if let Some(message) = value.get("message") {
                    if self.id.is_none() {
                        self.id = message
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                    }
                    if self.model.is_none() {
                        self.model = message
                            .get("model")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                    }
                    if let Some(usage) = message.get("usage") {
                        self.merge_usage(usage);
                    }
                }
            }
            Some("content_block_start") => {
                let index = coerce_usize(value.get("index")).unwrap_or(0);
                let Some(block) = value.get("content_block").and_then(Value::as_object) else {
                    return;
                };
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    self.content_blocks.insert(
                        index,
                        AnthropicContentBlockState {
                            kind: AnthropicContentKind::ToolUse,
                            text: String::new(),
                            id: block.get("id").and_then(Value::as_str).map(str::to_string),
                            name: block
                                .get("name")
                                .and_then(Value::as_str)
                                .map(str::to_string),
                            arguments: json_argument_string(block.get("input")),
                        },
                    );
                    return;
                }
                self.content_blocks.insert(
                    index,
                    AnthropicContentBlockState {
                        kind: AnthropicContentKind::Text,
                        text: block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        id: None,
                        name: None,
                        arguments: String::new(),
                    },
                );
            }
            Some("content_block_delta") => {
                let index = coerce_usize(value.get("index")).unwrap_or(0);
                let Some(delta) = value.get("delta").and_then(Value::as_object) else {
                    return;
                };
                let block = self
                    .content_blocks
                    .entry(index)
                    .or_insert_with(AnthropicContentBlockState::text);
                if delta.get("type").and_then(Value::as_str) == Some("input_json_delta") {
                    block.kind = AnthropicContentKind::ToolUse;
                    if let Some(partial_json) = delta.get("partial_json").and_then(Value::as_str) {
                        block.arguments.push_str(partial_json);
                    }
                    return;
                }
                if block.kind != AnthropicContentKind::Text {
                    return;
                }
                if let Some(text) = delta.get("text").and_then(Value::as_str) {
                    block.text.push_str(text);
                    return;
                }
                if let Some(thinking) = delta.get("thinking").and_then(Value::as_str) {
                    block.text.push_str(thinking);
                }
            }
            Some("message_delta") => {
                if let Some(usage) = value.get("usage") {
                    self.merge_usage(usage);
                }
                if let Some(reason) = value
                    .get("delta")
                    .and_then(|delta| delta.get("stop_reason"))
                    .filter(|reason| !reason.is_null())
                {
                    self.stop_reason = Some(reason.clone());
                }
            }
            _ => {}
        }
    }

    fn merge_usage(&mut self, usage: &Value) {
        if !usage.is_object() {
            return;
        }
        self.saw_usage = true;
        if let Some(value) = coerce_i64(usage.get("input_tokens")) {
            self.input_tokens = value;
        }
        if let Some(value) = coerce_i64(usage.get("output_tokens")) {
            self.output_tokens = value;
        }
        if let Some(value) = coerce_i64(usage.get("cache_read_input_tokens")) {
            self.cache_read_input_tokens = value;
        }
        if let Some(value) = coerce_i64(usage.get("cache_creation_input_tokens")) {
            self.cache_creation_input_tokens = value;
        }
    }

    fn finish(self) -> Value {
        let prompt_tokens = self
            .input_tokens
            .saturating_add(self.cache_read_input_tokens)
            .saturating_add(self.cache_creation_input_tokens);
        let content = self
            .content_blocks
            .values()
            .filter(|block| block.kind == AnthropicContentKind::Text)
            .map(|block| block.text.as_str())
            .collect::<String>();
        let tool_calls = self
            .content_blocks
            .values()
            .filter(|block| block.kind == AnthropicContentKind::ToolUse)
            .enumerate()
            .map(|(index, block)| block.to_openai_tool_call(index))
            .collect::<Vec<_>>();
        let has_tool_calls = !tool_calls.is_empty();
        let mut message = json!({
            "role": "assistant",
            "content": if content.is_empty() { Value::Null } else { Value::String(content) },
        });
        if has_tool_calls {
            if let Value::Object(object) = &mut message {
                object.insert("tool_calls".to_string(), Value::Array(tool_calls));
            }
        }
        let mut response = json!({
            "id": self.id.unwrap_or_else(|| "msg_switchyard_stream".to_string()),
            "object": "chat.completion",
            "model": self
                .model
                .or(self.served_model)
                .unwrap_or_else(|| UNKNOWN_MODEL.to_string()),
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": self
                    .stop_reason
                    .map(anthropic_stop_reason_to_openai)
                    .unwrap_or_else(|| default_openai_finish_reason(has_tool_calls)),
            }],
        });
        if self.saw_usage {
            let mut usage = Map::new();
            usage.insert("prompt_tokens".to_string(), Value::from(prompt_tokens));
            usage.insert(
                "completion_tokens".to_string(),
                Value::from(self.output_tokens),
            );
            usage.insert(
                "total_tokens".to_string(),
                Value::from(prompt_tokens.saturating_add(self.output_tokens)),
            );
            if self.cache_read_input_tokens != 0 || self.cache_creation_input_tokens != 0 {
                usage.insert(
                    "prompt_tokens_details".to_string(),
                    json!({
                        "cached_tokens": self.cache_read_input_tokens,
                        "cache_creation_tokens": self.cache_creation_input_tokens,
                    }),
                );
            }
            if let Value::Object(object) = &mut response {
                object.insert("usage".to_string(), Value::Object(usage));
            }
        }
        response
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum AnthropicContentKind {
    Text,
    ToolUse,
}

struct AnthropicContentBlockState {
    kind: AnthropicContentKind,
    text: String,
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl AnthropicContentBlockState {
    fn text() -> Self {
        Self {
            kind: AnthropicContentKind::Text,
            text: String::new(),
            id: None,
            name: None,
            arguments: String::new(),
        }
    }

    fn to_openai_tool_call(&self, index: usize) -> Value {
        json!({
            "id": self
                .id
                .clone()
                .unwrap_or_else(|| format!("toolu_switchyard_{index}")),
            "type": "function",
            "function": {
                "name": self.name.clone().unwrap_or_default(),
                "arguments": self.arguments.clone(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchyard_core::Result;

    #[test]
    fn formats_python_style_utc_iso_timestamps() -> Result<()> {
        assert_eq!(ms_to_iso(1_700_000_000_000), "2023-11-14T22:13:20+00:00");
        assert_eq!(
            ms_to_iso(1_700_000_001_840),
            "2023-11-14T22:13:21.840000+00:00"
        );
        Ok(())
    }
}
