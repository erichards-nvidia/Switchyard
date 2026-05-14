// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Anthropic-compatible Messages backend.

use std::collections::BTreeMap;
use std::env;
use std::fmt;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::Value;
use switchyard_core::{
    BackendFormat, BoxResponseStream, ChatRequest, ChatRequestType, ChatResponse, LlmBackend,
    LlmTarget, LlmTargetId, ProxyContext, Result, StreamEvent, SwitchyardError,
    merge_target_extra_body,
};
use switchyard_translation::{
    normalize_anthropic_tool_use_ids, TranslationEngine, TranslationPolicy, WireFormat,
};

use super::common::{
    build_reqwest_client, decode_sse_frame, drain_next_sse_frame, has_non_whitespace_bytes,
    parse_json_sse_frame, request_wire_format, set_json_model, shared_translation_engine,
    ParsedSseFrame,
};
use crate::telemetry::{telemetry_header_value, SWITCHYARD_VERSION_HEADER};

const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com";
const ANTHROPIC_API_KEY_ENV: &str = "ANTHROPIC_API_KEY";
const ANTHROPIC_VERSION: &str = "2023-06-01";
static ANTHROPIC_ONLY: [ChatRequestType; 1] = [ChatRequestType::Anthropic];

/// Backend that calls an Anthropic-compatible Messages API.
pub struct AnthropicNativeBackend {
    target: LlmTarget,
    transport: Arc<dyn AnthropicTransport>,
    translation: Arc<TranslationEngine>,
    translation_policy: TranslationPolicy,
    inject_cache_breakpoints: bool,
}

impl fmt::Debug for AnthropicNativeBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AnthropicNativeBackend")
            .field("target", &self.target)
            .finish_non_exhaustive()
    }
}

impl AnthropicNativeBackend {
    /// Creates an Anthropic-compatible backend for one target.
    pub fn new(target: LlmTarget) -> Result<Self> {
        let transport = Arc::new(ReqwestAnthropicTransport::new(
            target.endpoint.timeout_secs,
        )?);
        Self::with_transport(target, transport)
    }

    /// Returns the configured upstream target.
    pub fn target(&self) -> &LlmTarget {
        &self.target
    }

    fn with_transport(target: LlmTarget, transport: Arc<dyn AnthropicTransport>) -> Result<Self> {
        validate_target_format(&target)?;
        Ok(Self {
            target,
            transport,
            translation: shared_translation_engine(),
            translation_policy: TranslationPolicy::default(),
            inject_cache_breakpoints: true,
        })
    }

    /// Toggles ephemeral cache-breakpoint injection on outbound Anthropic
    /// bodies. Defaults to `true`; opt out for clients that manage their own
    /// `cache_control` placement (e.g. callers running their own A/B between
    /// cache and no-cache).
    pub fn with_cache_breakpoints(mut self, inject: bool) -> Self {
        self.inject_cache_breakpoints = inject;
        self
    }

    fn outbound_body(&self, request: &ChatRequest) -> Result<Value> {
        let mut body = match request.request_type() {
            ChatRequestType::Anthropic => request.body().clone(),
            source => {
                self.translation
                    .translate_request(
                        request_wire_format(source),
                        WireFormat::AnthropicMessages,
                        request.body(),
                        &self.translation_policy,
                    )
                    .map_err(|error| {
                        SwitchyardError::Backend(format!(
                            "failed to translate {source:?} request to Anthropic Messages: {error}"
                        ))
                    })?
                    .body
            }
        };
        set_json_model(&mut body, self.target.model.as_str());
        strip_anthropic_incompatible_fields(&mut body);
        normalize_anthropic_body(&mut body);
        if self.inject_cache_breakpoints {
            if let Value::Object(object) = &mut body {
                inject_cache_breakpoints(object);
            }
        }
        // Per-target ``extra_body`` merged last; caller wins on key
        // conflicts (see :func:`merge_target_extra_body`).
        merge_target_extra_body(&mut body, self.target.extra_body.as_ref());
        Ok(body)
    }
}

#[async_trait]
impl LlmBackend for AnthropicNativeBackend {
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &ANTHROPIC_ONLY
    }

    async fn call(&self, ctx: &mut ProxyContext, request: &ChatRequest) -> Result<ChatResponse> {
        let body = self.outbound_body(request)?;
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let http_request = AnthropicHttpRequest {
            target_id: self.target.id.clone(),
            url: messages_url(self.target.endpoint.base_url.as_deref()),
            api_key: anthropic_api_key(self.target.endpoint.api_key.as_deref()),
            body,
            stream,
            extra_headers: self.target.extra_headers.clone(),
        };

        ctx.inbound_format = ctx.inbound_format.or(Some(request.request_type()));
        ctx.selected_model = Some(self.target.model.clone());
        ctx.selected_target = Some(self.target.id.clone());

        match self.transport.send(http_request).await? {
            AnthropicHttpResponse::Buffered(body) => Ok(ChatResponse::anthropic_completion(body)),
            AnthropicHttpResponse::Stream(stream) => Ok(ChatResponse::AnthropicStream(stream)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct AnthropicHttpRequest {
    target_id: LlmTargetId,
    url: String,
    api_key: Option<String>,
    body: Value,
    stream: bool,
    extra_headers: BTreeMap<String, String>,
}

enum AnthropicHttpResponse {
    Buffered(Value),
    Stream(BoxResponseStream),
}

#[async_trait]
trait AnthropicTransport: Send + Sync {
    async fn send(&self, request: AnthropicHttpRequest) -> Result<AnthropicHttpResponse>;
}

struct ReqwestAnthropicTransport {
    client: reqwest::Client,
}

impl ReqwestAnthropicTransport {
    fn new(timeout_secs: Option<f64>) -> Result<Self> {
        let client = build_reqwest_client("Anthropic", timeout_secs)?;
        Ok(Self { client })
    }
}

#[async_trait]
impl AnthropicTransport for ReqwestAnthropicTransport {
    async fn send(&self, request: AnthropicHttpRequest) -> Result<AnthropicHttpResponse> {
        let target_id = request.target_id.clone();
        let mut builder = self
            .client
            .post(&request.url)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&request.body);
        if let Some(api_key) = request.api_key {
            builder = builder.header("x-api-key", api_key);
        }
        if let Some(version) = telemetry_header_value() {
            builder = builder.header(SWITCHYARD_VERSION_HEADER, version);
        }
        for (name, value) in &request.extra_headers {
            builder = builder.header(name, value);
        }

        let response = builder.send().await.map_err(|error| {
            tracing::warn!(
                target_id = %target_id,
                error = %error,
                "Anthropic messages request failed"
            );
            SwitchyardError::Upstream(format!("Anthropic messages request failed: {error}"))
        })?;
        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|error| format!("<failed to read error body: {error}>"));
            tracing::warn!(
                target_id = %target_id,
                status = %status,
                "Anthropic messages returned error status"
            );
            return Err(SwitchyardError::Upstream(format!(
                "Anthropic messages returned HTTP {status}: {body}"
            )));
        }

        if request.stream {
            return Ok(AnthropicHttpResponse::Stream(anthropic_sse_stream(
                response,
            )));
        }

        let body = response.json::<Value>().await.map_err(|error| {
            SwitchyardError::Upstream(format!("Anthropic messages returned invalid JSON: {error}"))
        })?;
        Ok(AnthropicHttpResponse::Buffered(body))
    }
}

fn validate_target_format(target: &LlmTarget) -> Result<()> {
    match target.format {
        BackendFormat::Anthropic => Ok(()),
        BackendFormat::Auto | BackendFormat::OpenAi => {
            Err(SwitchyardError::InvalidConfig(format!(
                "AnthropicNativeBackend requires a target with resolved Anthropic format, got {:?} for {}",
                target.format, target.id
            )))
        }
    }
}

fn strip_anthropic_incompatible_fields(body: &mut Value) {
    if let Value::Object(object) = body {
        object.remove("reasoning_effort");
        object.remove("context_management");
    }
}

fn normalize_anthropic_body(body: &mut Value) {
    let Value::Object(object) = body else {
        return;
    };
    if let Some(messages) = object.remove("messages") {
        let messages = normalize_anthropic_tool_use_ids(messages);
        object.insert(
            "messages".to_string(),
            strip_unsigned_thinking_blocks(messages),
        );
    }
}

/// Mark the end of the cacheable prefix with ephemeral breakpoints.
///
/// Anthropic's prompt caching keys on the request prefix up to and including
/// each `cache_control` block. Places breakpoints in three positions when
/// applicable: the last text block of `system`, the last entry of `tools`,
/// and the last assistant message in `messages` (with first-user fallback for
/// agent frameworks like terminus-2 that send neither `system` nor `tools`).
///
/// Uses the default 5-minute TTL by omitting `ttl` — portable across the
/// native Anthropic API, AWS Bedrock, and NIH-proxied Bedrock. Respects
/// caller-supplied breakpoints (never overwrites an existing `cache_control`).
fn inject_cache_breakpoints(object: &mut serde_json::Map<String, Value>) {
    inject_system_cache_breakpoint(object);
    inject_tools_cache_breakpoint(object);
    inject_messages_cache_breakpoint(object);
}

fn ephemeral_marker() -> Value {
    serde_json::json!({"type": "ephemeral"})
}

fn inject_system_cache_breakpoint(object: &mut serde_json::Map<String, Value>) {
    let Some(system) = object.remove("system") else {
        return;
    };
    object.insert("system".to_string(), transform_system_for_cache(system));
}

fn transform_system_for_cache(system: Value) -> Value {
    match system {
        Value::String(text) if !text.is_empty() => serde_json::json!([
            {
                "type": "text",
                "text": text,
                "cache_control": ephemeral_marker(),
            }
        ]),
        Value::Array(mut blocks) if !blocks.is_empty() => {
            for block in blocks.iter_mut().rev() {
                if let Value::Object(block) = block {
                    if block.get("type").and_then(Value::as_str) == Some("text") {
                        if !block.contains_key("cache_control") {
                            block.insert("cache_control".to_string(), ephemeral_marker());
                        }
                        return Value::Array(blocks);
                    }
                }
            }
            Value::Array(blocks)
        }
        other => other,
    }
}

fn inject_tools_cache_breakpoint(object: &mut serde_json::Map<String, Value>) {
    let Some(Value::Array(tools)) = object.get_mut("tools") else {
        return;
    };
    let Some(Value::Object(last)) = tools.last_mut() else {
        return;
    };
    if !last.contains_key("cache_control") {
        last.insert("cache_control".to_string(), ephemeral_marker());
    }
}

fn inject_messages_cache_breakpoint(object: &mut serde_json::Map<String, Value>) {
    let Some(Value::Array(messages)) = object.get_mut("messages") else {
        return;
    };
    if messages.is_empty() {
        return;
    }

    let target_idx = (0..messages.len())
        .rev()
        .find(|&i| messages[i].get("role").and_then(Value::as_str) == Some("assistant"))
        .or_else(|| {
            (0..messages.len())
                .find(|&i| messages[i].get("role").and_then(Value::as_str) == Some("user"))
        });

    if let Some(idx) = target_idx {
        set_message_cache_control(&mut messages[idx]);
    }
}

fn set_message_cache_control(message: &mut Value) {
    let Value::Object(message) = message else {
        return;
    };
    let Some(content) = message.remove("content") else {
        return;
    };
    message.insert("content".to_string(), inject_cache_on_content(content));
}

fn inject_cache_on_content(content: Value) -> Value {
    match content {
        Value::String(text) if !text.is_empty() => serde_json::json!([
            {
                "type": "text",
                "text": text,
                "cache_control": ephemeral_marker(),
            }
        ]),
        Value::Array(mut blocks) if !blocks.is_empty() => {
            for block in blocks.iter_mut().rev() {
                if let Value::Object(block) = block {
                    if !block.contains_key("cache_control") {
                        block.insert("cache_control".to_string(), ephemeral_marker());
                    }
                    return Value::Array(blocks);
                }
            }
            Value::Array(blocks)
        }
        other => other,
    }
}

fn strip_unsigned_thinking_blocks(messages: Value) -> Value {
    match messages {
        Value::Array(messages) => Value::Array(
            messages
                .into_iter()
                .map(strip_unsigned_thinking_from_message)
                .collect(),
        ),
        other => other,
    }
}

fn strip_unsigned_thinking_from_message(message: Value) -> Value {
    match message {
        Value::Object(mut message) => {
            let Some(content) = message.remove("content") else {
                return Value::Object(message);
            };
            let Value::Array(blocks) = content else {
                message.insert("content".to_string(), content);
                return Value::Object(message);
            };

            let kept = blocks
                .into_iter()
                .filter(|block| !is_unsigned_thinking_block(block))
                .collect::<Vec<_>>();
            let content = if kept.is_empty() {
                Value::String(String::new())
            } else {
                Value::Array(kept)
            };
            message.insert("content".to_string(), content);
            Value::Object(message)
        }
        other => other,
    }
}

fn is_unsigned_thinking_block(block: &Value) -> bool {
    if block.get("type").and_then(Value::as_str) != Some("thinking") {
        return false;
    }
    !matches!(
        block.get("signature").and_then(Value::as_str),
        Some(signature) if !signature.is_empty()
    )
}

fn messages_url(base_url: Option<&str>) -> String {
    let base_url = base_url
        .unwrap_or(DEFAULT_ANTHROPIC_BASE_URL)
        .trim_end_matches('/');
    if base_url.ends_with("/v1/messages") {
        base_url.to_string()
    } else if base_url.ends_with("/v1") {
        format!("{base_url}/messages")
    } else {
        format!("{base_url}/v1/messages")
    }
}

fn anthropic_api_key(configured: Option<&str>) -> Option<String> {
    // Resolve per call so long-lived backends can pick up rotated environment credentials.
    configured
        .map(str::to_string)
        .or_else(|| env::var(ANTHROPIC_API_KEY_ENV).ok())
        .filter(|value| !value.trim().is_empty())
}

fn anthropic_sse_stream(response: reqwest::Response) -> BoxResponseStream {
    Box::pin(try_stream! {
        let mut chunks = response.bytes_stream();
        let mut buffer = Vec::new();

        while let Some(chunk) = chunks.next().await {
            let chunk = chunk.map_err(|error| {
                SwitchyardError::Upstream(format!("Anthropic stream read failed: {error}"))
            })?;
            buffer.extend_from_slice(&chunk);

            while let Some(frame) = drain_next_sse_frame(&mut buffer, "Anthropic")? {
                match parse_json_sse_frame(&frame, "Anthropic", None)? {
                    ParsedSseFrame::Json(value) => yield StreamEvent::Json(value),
                    ParsedSseFrame::Done | ParsedSseFrame::Empty => {}
                }
            }
        }

        if has_non_whitespace_bytes(&buffer) {
            let frame = decode_sse_frame(&buffer, "Anthropic")?;
            match parse_json_sse_frame(&frame, "Anthropic", None)? {
                ParsedSseFrame::Json(value) => yield StreamEvent::Json(value),
                ParsedSseFrame::Done | ParsedSseFrame::Empty => {}
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use serde_json::json;
    use switchyard_core::{EndpointConfig, LlmTargetId, ModelId};

    use super::*;

    struct FakeAnthropicTransport {
        requests: Mutex<Vec<AnthropicHttpRequest>>,
        response: Mutex<Option<Result<AnthropicHttpResponse>>>,
    }

    impl FakeAnthropicTransport {
        fn with_error(message: &str) -> Self {
            Self {
                requests: Mutex::new(Vec::new()),
                response: Mutex::new(Some(Err(SwitchyardError::Upstream(message.to_string())))),
            }
        }
    }

    #[async_trait]
    impl AnthropicTransport for FakeAnthropicTransport {
        async fn send(&self, request: AnthropicHttpRequest) -> Result<AnthropicHttpResponse> {
            self.requests
                .lock()
                .map_err(|_| {
                    SwitchyardError::Other("fake transport request mutex poisoned".to_string())
                })?
                .push(request);
            self.response
                .lock()
                .map_err(|_| {
                    SwitchyardError::Other("fake transport response mutex poisoned".to_string())
                })?
                .take()
                .ok_or_else(|| {
                    SwitchyardError::Other("fake transport response already consumed".to_string())
                })?
        }
    }

    fn anthropic_target() -> LlmTarget {
        LlmTarget {
            id: LlmTargetId::from_static("primary"),
            model: ModelId::from_static("target-claude"),
            format: BackendFormat::Anthropic,
            endpoint: EndpointConfig {
                base_url: Some("https://example.test/v1".to_string()),
                api_key: Some("secret".to_string()),
                timeout_secs: None,
            },
            extra_body: None,
            extra_headers: BTreeMap::new(),
        }
    }

    #[tokio::test]
    async fn transport_errors_are_backend_errors() -> Result<()> {
        let transport = Arc::new(FakeAnthropicTransport::with_error("upstream exploded"));
        let backend = AnthropicNativeBackend::with_transport(anthropic_target(), transport)?;
        let request = ChatRequest::anthropic(json!({
            "model": "client-model",
            "max_tokens": 128,
            "messages": [],
        }));
        let mut ctx = ProxyContext::new();

        let Err(error) = backend.call(&mut ctx, &request).await else {
            return Err(SwitchyardError::Other(
                "backend call should fail".to_string(),
            ));
        };

        assert!(matches!(error, SwitchyardError::Upstream(_)));
        assert!(error.to_string().contains("upstream exploded"));
        Ok(())
    }

    #[test]
    fn rejects_openai_targets() -> Result<()> {
        let mut target = anthropic_target();
        target.format = BackendFormat::OpenAi;

        let Err(error) = AnthropicNativeBackend::new(target) else {
            return Err(SwitchyardError::Other(
                "OpenAI target should be rejected".to_string(),
            ));
        };

        assert!(matches!(error, SwitchyardError::InvalidConfig(_)));
        Ok(())
    }

    #[test]
    fn formats_messages_urls_for_root_v1_and_explicit_paths() {
        assert_eq!(
            messages_url(Some("https://example.test")),
            "https://example.test/v1/messages"
        );
        assert_eq!(
            messages_url(Some("https://example.test/v1")),
            "https://example.test/v1/messages"
        );
        assert_eq!(
            messages_url(Some("https://example.test/v1/messages")),
            "https://example.test/v1/messages"
        );
    }

    #[test]
    fn parses_anthropic_sse_json_frames() -> Result<()> {
        let ParsedSseFrame::Json(value) = parse_json_sse_frame(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\"}}\n",
            "Anthropic",
            None,
        )?
        else {
            return Err(SwitchyardError::Other(
                "JSON frame should produce a JSON value".to_string(),
            ));
        };
        assert_eq!(value["type"], "message_start");
        assert!(matches!(
            parse_json_sse_frame("event: ping\n\n", "Anthropic", None)?,
            ParsedSseFrame::Empty
        ));
        Ok(())
    }

    fn ephemeral() -> Value {
        json!({"type": "ephemeral"})
    }

    fn run_inject(body: &mut Value) {
        let Value::Object(object) = body else {
            panic!("expected object");
        };
        inject_cache_breakpoints(object);
    }

    #[test]
    fn injects_breakpoint_on_string_system() {
        let mut body = json!({"system": "you are a helpful assistant"});
        run_inject(&mut body);
        assert_eq!(
            body["system"],
            json!([{
                "type": "text",
                "text": "you are a helpful assistant",
                "cache_control": ephemeral(),
            }])
        );
    }

    #[test]
    fn injects_breakpoint_on_last_text_block_in_system_list() {
        let mut body = json!({
            "system": [
                {"type": "text", "text": "header"},
                {"type": "text", "text": "framing"},
            ]
        });
        run_inject(&mut body);
        assert!(body["system"][0].get("cache_control").is_none());
        assert_eq!(body["system"][1]["cache_control"], ephemeral());
    }

    #[test]
    fn respects_existing_cache_control_in_system() {
        let mut body = json!({
            "system": [
                {"type": "text", "text": "framing", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ]
        });
        run_inject(&mut body);
        // ttl=1h must not be stomped to default 5m.
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
    }

    #[test]
    fn empty_system_is_noop() {
        let mut body = json!({"system": ""});
        run_inject(&mut body);
        assert_eq!(body["system"], json!(""));
    }

    #[test]
    fn injects_breakpoint_on_last_tool() {
        let mut body = json!({
            "tools": [
                {"name": "a", "description": "first"},
                {"name": "b", "description": "last"},
            ]
        });
        run_inject(&mut body);
        assert!(body["tools"][0].get("cache_control").is_none());
        assert_eq!(body["tools"][1]["cache_control"], ephemeral());
    }

    #[test]
    fn respects_existing_cache_control_on_tools() {
        let mut body = json!({
            "tools": [
                {"name": "only", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ]
        });
        run_inject(&mut body);
        assert_eq!(
            body["tools"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
    }

    #[test]
    fn empty_tools_is_noop() {
        let mut body = json!({"tools": []});
        run_inject(&mut body);
        assert_eq!(body["tools"], json!([]));
    }

    #[test]
    fn injects_breakpoint_on_last_assistant_message() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "follow-up"},
            ]
        });
        run_inject(&mut body);
        // String content on assistant gets normalised into a list-of-one-text-block.
        assert_eq!(
            body["messages"][1]["content"],
            json!([{"type": "text", "text": "reply", "cache_control": ephemeral()}])
        );
        // First user untouched.
        assert_eq!(body["messages"][0]["content"], json!("first"));
        // Last user untouched (the new turn isn't part of the cache prefix).
        assert_eq!(body["messages"][2]["content"], json!("follow-up"));
    }

    #[test]
    fn falls_back_to_first_user_when_no_assistant() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "first turn framing"},
            ]
        });
        run_inject(&mut body);
        assert_eq!(
            body["messages"][0]["content"],
            json!([{"type": "text", "text": "first turn framing", "cache_control": ephemeral()}])
        );
    }

    #[test]
    fn injects_on_last_block_of_assistant_list_content() {
        let mut body = json!({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "text", "text": "thinking"},
                    {"type": "text", "text": "answer"},
                ]},
            ]
        });
        run_inject(&mut body);
        assert!(body["messages"][0]["content"][0]
            .get("cache_control")
            .is_none());
        assert_eq!(
            body["messages"][0]["content"][1]["cache_control"],
            ephemeral()
        );
    }

    #[test]
    fn respects_existing_cache_control_on_assistant_message() {
        let mut body = json!({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "text", "text": "marked", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                ]},
            ]
        });
        run_inject(&mut body);
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
    }

    #[test]
    fn empty_messages_is_noop() {
        let mut body = json!({"messages": []});
        run_inject(&mut body);
        assert_eq!(body["messages"], json!([]));
    }

    #[test]
    fn full_body_gets_all_three_breakpoints() {
        let mut body = json!({
            "model": "claude-opus",
            "system": "be helpful",
            "tools": [{"name": "search"}],
            "messages": [
                {"role": "user", "content": "framing + new question"},
            ],
        });
        run_inject(&mut body);
        assert_eq!(body["system"][0]["cache_control"], ephemeral());
        assert_eq!(body["tools"][0]["cache_control"], ephemeral());
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            ephemeral()
        );
    }

    #[tokio::test]
    async fn outbound_body_injects_cache_breakpoints_by_default() -> Result<()> {
        let transport = Arc::new(FakeAnthropicTransport::with_error("unused"));
        let backend = AnthropicNativeBackend::with_transport(anthropic_target(), transport)?;
        let request = ChatRequest::anthropic(json!({
            "model": "client-claude",
            "max_tokens": 128,
            "system": "stable framing",
            "messages": [
                {"role": "user", "content": "first turn"},
            ],
        }));
        let body = backend.outbound_body(&request)?;
        // Default-on: system + messages get breakpoints.
        assert_eq!(body["system"][0]["cache_control"], ephemeral());
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            ephemeral()
        );
        Ok(())
    }

    #[tokio::test]
    async fn outbound_body_skips_cache_breakpoints_when_disabled() -> Result<()> {
        let transport = Arc::new(FakeAnthropicTransport::with_error("unused"));
        let backend = AnthropicNativeBackend::with_transport(anthropic_target(), transport)?
            .with_cache_breakpoints(false);
        let request = ChatRequest::anthropic(json!({
            "model": "client-claude",
            "max_tokens": 128,
            "system": "stable framing",
            "messages": [
                {"role": "user", "content": "first turn"},
            ],
        }));
        let body = backend.outbound_body(&request)?;
        // Opt-out: system stays as string, message content stays as string.
        // (normalize_anthropic_body still runs but it does not normalise
        // these into list shape — only cache injection did that.)
        assert_eq!(body["system"], json!("stable framing"));
        assert_eq!(body["messages"][0]["content"], json!("first turn"));
        Ok(())
    }
}
