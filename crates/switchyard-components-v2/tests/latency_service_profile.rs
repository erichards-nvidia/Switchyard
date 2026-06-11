// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public API tests for the components-v2 latency-service profile config.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use switchyard_components_v2::{
    profile_stats_accumulator, LatencyServiceProfileConfig, ProfileConfig, ProfileInput,
    ProfileRunner, RequestMetadata,
};
use switchyard_core::{
    BackendFormat, ChatRequest, ChatResponse, EndpointConfig, LlmTarget, LlmTargetId, ModelId,
    Result, SwitchyardError,
};

fn target(id: &str, model: &str) -> Result<LlmTarget> {
    let mut target = LlmTarget::new(LlmTargetId::new(id)?, ModelId::new(model)?);
    target.format = BackendFormat::OpenAi;
    Ok(target)
}

fn config(targets: Vec<LlmTarget>) -> LatencyServiceProfileConfig {
    LatencyServiceProfileConfig {
        latency_service_url: "http://latency.test".to_string(),
        targets,
        poll_timeout_secs: 5.0,
        max_retries: 2,
    }
}

fn openai_target(id: &'static str, model: &'static str, base_url: &str) -> LlmTarget {
    LlmTarget {
        id: LlmTargetId::from_static(id),
        model: ModelId::from_static(model),
        format: BackendFormat::OpenAi,
        endpoint: EndpointConfig {
            base_url: Some(base_url.to_string()),
            api_key: Some("test-key".to_string()),
            timeout_secs: Some(5.0),
        },
        extra_body: None,
        extra_headers: BTreeMap::new(),
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct MockCounts {
    health: u64,
    fast: u64,
    slow: u64,
    fast_body: Option<Value>,
    slow_body: Option<Value>,
}

#[derive(Clone, Debug, PartialEq)]
struct HttpRequest {
    method: String,
    path: String,
    body: Value,
}

struct MockLatencyOpenAiServer {
    base_url: String,
    counts: Arc<Mutex<MockCounts>>,
    handle: Option<JoinHandle<Result<()>>>,
}

impl MockLatencyOpenAiServer {
    fn spawn(requests: usize) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|error| SwitchyardError::Other(format!("bind failed: {error}")))?;
        listener
            .set_nonblocking(true)
            .map_err(|error| SwitchyardError::Other(format!("nonblocking failed: {error}")))?;
        let address = listener
            .local_addr()
            .map_err(|error| SwitchyardError::Other(format!("local addr failed: {error}")))?;
        let counts = Arc::new(Mutex::new(MockCounts::default()));
        let counts_for_thread = Arc::clone(&counts);
        let handle = thread::spawn(move || run_mock_server(listener, requests, counts_for_thread));
        Ok(Self {
            base_url: format!("http://{address}"),
            counts,
            handle: Some(handle),
        })
    }

    fn base_url(&self) -> String {
        self.base_url.clone()
    }

    fn finish(&mut self) -> Result<MockCounts> {
        if let Some(handle) = self.handle.take() {
            handle
                .join()
                .map_err(|_| SwitchyardError::Other("mock server thread panicked".into()))??;
        }
        self.counts
            .lock()
            .map(|counts| counts.clone())
            .map_err(|_| SwitchyardError::Other("mock counts mutex poisoned".into()))
    }
}

fn run_mock_server(
    listener: TcpListener,
    requests: usize,
    counts: Arc<Mutex<MockCounts>>,
) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut handled = 0;
    while handled < requests && Instant::now() < deadline {
        match listener.accept() {
            Ok((mut stream, _address)) => {
                let request = read_http_request(&stream)?;
                let body = response_for_request(request, &counts)?;
                write_json_response(&mut stream, 200, body)?;
                handled += 1;
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => {
                return Err(SwitchyardError::Other(format!("accept failed: {error}")));
            }
        }
    }
    if handled != requests {
        return Err(SwitchyardError::Other(format!(
            "mock server handled {handled} of {requests} expected requests"
        )));
    }
    Ok(())
}

fn read_http_request(stream: &std::net::TcpStream) -> Result<HttpRequest> {
    let mut reader = BufReader::new(
        stream
            .try_clone()
            .map_err(|error| SwitchyardError::Other(format!("clone stream failed: {error}")))?,
    );
    let mut first_line = String::new();
    reader
        .read_line(&mut first_line)
        .map_err(|error| SwitchyardError::Other(format!("read request line failed: {error}")))?;
    let mut parts = first_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| SwitchyardError::Other("missing request method".into()))?
        .to_string();
    let path = parts
        .next()
        .ok_or_else(|| SwitchyardError::Other("missing request path".into()))?
        .to_string();

    let mut content_length = 0;
    loop {
        let mut line = String::new();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|error| SwitchyardError::Other(format!("read header failed: {error}")))?;
        if bytes == 0 || line == "\r\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(raw_length) = lower.strip_prefix("content-length:") {
            content_length = raw_length
                .trim()
                .parse::<usize>()
                .map_err(|error| SwitchyardError::Other(format!("bad content length: {error}")))?;
        }
    }

    let mut raw_body = vec![0; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut raw_body)
            .map_err(|error| SwitchyardError::Other(format!("read body failed: {error}")))?;
    }
    let body = if raw_body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&raw_body)
            .map_err(|error| SwitchyardError::Other(format!("decode request body: {error}")))?
    };
    Ok(HttpRequest { method, path, body })
}

fn response_for_request(request: HttpRequest, counts: &Arc<Mutex<MockCounts>>) -> Result<Value> {
    if request.method == "GET" && request.path.starts_with("/v1/endpoints/health") {
        let mut counts = counts
            .lock()
            .map_err(|_| SwitchyardError::Other("mock counts mutex poisoned".into()))?;
        counts.health = counts.health.saturating_add(1);
        return Ok(json!({
            "endpoint_health": {
                "fast": {"status": "healthy", "last_latency_ms": 10.0},
                "slow": {"status": "degraded", "last_latency_ms": 1.0}
            }
        }));
    }

    if request.method == "POST" && request.path == "/fast/v1/chat/completions" {
        let mut counts = counts
            .lock()
            .map_err(|_| SwitchyardError::Other("mock counts mutex poisoned".into()))?;
        counts.fast = counts.fast.saturating_add(1);
        counts.fast_body = Some(request.body.clone());
        return Ok(openai_completion("fast", request.body));
    }

    if request.method == "POST" && request.path == "/slow/v1/chat/completions" {
        let mut counts = counts
            .lock()
            .map_err(|_| SwitchyardError::Other("mock counts mutex poisoned".into()))?;
        counts.slow = counts.slow.saturating_add(1);
        counts.slow_body = Some(request.body.clone());
        return Ok(openai_completion("slow", request.body));
    }

    Err(SwitchyardError::Other(format!(
        "unexpected mock request {} {}",
        request.method, request.path
    )))
}

fn openai_completion(endpoint: &'static str, request_body: Value) -> Value {
    json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": request_body.get("model").cloned().unwrap_or(Value::Null),
        "mock_endpoint": endpoint,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "total_tokens": 3
        }
    })
}

fn write_json_response(stream: &mut std::net::TcpStream, status: u16, body: Value) -> Result<()> {
    let body = serde_json::to_string(&body)
        .map_err(|error| SwitchyardError::Other(format!("encode response body: {error}")))?;
    let response = format!(
        "HTTP/1.1 {status} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(response.as_bytes())
        .map_err(|error| SwitchyardError::Other(format!("write response failed: {error}")))
}

#[test]
fn profile_config_build_uses_existing_native_backend_stack() -> Result<()> {
    let config = config(vec![
        target("fast", "upstream-fast")?,
        target("slow", "upstream-slow")?,
    ]);

    let profile = config.build()?;

    assert_eq!(profile.health_snapshot().len(), 2);
    assert!(!profile.is_ready());
    Ok(())
}

#[tokio::test]
async fn profile_polls_and_routes_native_openai_call_to_healthy_target() -> Result<()> {
    profile_stats_accumulator().reset()?;
    let mut server = MockLatencyOpenAiServer::spawn(2)?;
    let fast = openai_target(
        "fast",
        "upstream-fast-native",
        &format!("{}/fast/v1", server.base_url()),
    );
    let slow = openai_target(
        "slow",
        "upstream-slow-native",
        &format!("{}/slow/v1", server.base_url()),
    );
    let config = LatencyServiceProfileConfig {
        latency_service_url: server.base_url(),
        targets: vec![fast, slow],
        poll_timeout_secs: 5.0,
        max_retries: 0,
    };
    let profile = config.build()?;

    profile.poll_once().await?;
    let response = profile
        .run(ProfileInput {
            request: ChatRequest::openai_chat(json!({
                "model": "client-model",
                "messages": [{"role": "user", "content": "route me"}],
                "max_tokens": 8
            })),
            metadata: RequestMetadata::default(),
        })
        .await?;

    match response {
        ChatResponse::OpenAiCompletion(body) => {
            assert_eq!(body.body()["mock_endpoint"], "fast");
            assert_eq!(body.body()["model"], "upstream-fast-native");
        }
        _ => return Err(SwitchyardError::Other("unexpected response shape".into())),
    }
    let counts = server.finish()?;
    assert_eq!(counts.health, 1);
    assert_eq!(counts.fast, 1);
    assert_eq!(counts.slow, 0);
    assert_eq!(
        counts
            .fast_body
            .as_ref()
            .and_then(|body| body.get("model"))
            .and_then(Value::as_str),
        Some("upstream-fast-native")
    );

    let stats = profile_stats_accumulator().snapshot()?;
    let model = stats
        .models
        .get("upstream-fast-native")
        .ok_or_else(|| SwitchyardError::Other("global v2 stats should include model".into()))?;
    assert!(model.calls >= 1);
    assert!(model.prompt_tokens >= 2);
    assert!(model.completion_tokens >= 1);
    Ok(())
}

#[test]
fn profile_config_macro_adds_type_metadata_and_strict_serde() -> Result<()> {
    let config = config(vec![target("fast", "upstream-fast")?]);

    assert_eq!(LatencyServiceProfileConfig::PROFILE_TYPE, "latency-service");
    assert_eq!(config.profile_type(), "latency-service");

    let old_poller_field = json!({
        "latency_service_url": "http://latency.test",
        "targets": config.targets,
        "poll_timeout_secs": 5.0,
        "max_retries": 2,
        "poll_interval_secs": 1.0,
    });
    let error = serde_json::from_value::<LatencyServiceProfileConfig>(old_poller_field)
        .err()
        .ok_or_else(|| SwitchyardError::Other("unknown profile field should fail".into()))?;
    assert!(error.to_string().contains("unknown field"));
    Ok(())
}

#[test]
fn invalid_profile_config_is_rejected_by_build() -> Result<()> {
    let fast = target("fast", "upstream-fast")?;
    let duplicate = config(vec![fast.clone(), fast]);

    match duplicate.build() {
        Err(SwitchyardError::InvalidConfig(message)) => {
            assert!(message.contains("duplicate target fast"));
        }
        Ok(_) => {
            return Err(SwitchyardError::Other(
                "duplicate targets should reject profile construction".into(),
            ));
        }
        Err(other) => {
            return Err(SwitchyardError::Other(format!(
                "expected InvalidConfig, got {other}"
            )));
        }
    }

    let mut bad_timeout = config(vec![target("fast", "upstream-fast")?]);
    bad_timeout.poll_timeout_secs = f64::INFINITY;
    match bad_timeout.build() {
        Err(SwitchyardError::InvalidConfig(message)) => {
            assert!(message.contains("poll_timeout_secs"));
        }
        Ok(_) => {
            return Err(SwitchyardError::Other(
                "invalid timeout should reject profile construction".into(),
            ));
        }
        Err(other) => {
            return Err(SwitchyardError::Other(format!(
                "expected InvalidConfig, got {other}"
            )));
        }
    }
    Ok(())
}
