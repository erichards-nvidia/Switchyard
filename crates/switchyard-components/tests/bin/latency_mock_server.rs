// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};

type ServerResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

// Request counters let the integration test verify that routing reached the
// expected target backend, not just that a response shape looked valid.
#[derive(Default, Serialize)]
struct RequestCounts {
    health: u64,
    fast: u64,
    slow: u64,
}

struct CapturedRequest {
    // Minimal request capture is enough for this binary and avoids pulling in a
    // second async HTTP server stack for one deterministic test fixture.
    method: String,
    path: String,
    body: Value,
}

fn main() -> ServerResult<()> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?;
    // The parent test reads this single line to discover the ephemeral port.
    println!("READY http://{address}");
    io::stdout().flush()?;

    let mut counts = RequestCounts::default();
    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                if let Err(error) = handle_connection(&mut stream, &mut counts) {
                    eprintln!("ERROR {error}");
                }
            }
            Err(error) => {
                eprintln!("ERROR accept failed: {error}");
            }
        }
    }
    Ok(())
}

fn handle_connection(stream: &mut TcpStream, counts: &mut RequestCounts) -> ServerResult<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let request = read_request(stream)?;

    // The health route marks `fast` healthy and `slow` degraded, so a real
    // OpenAI native backend call should land on `/fast/v1/chat/completions`.
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", path) if path.starts_with("/v1/endpoints/health") => {
            counts.health += 1;
            write_json(
                stream,
                200,
                json!({
                    "endpoint_health": {
                        "fast": {"status": "healthy", "last_latency_ms": 5.0},
                        "slow": {"status": "degraded", "last_latency_ms": 500.0}
                    }
                }),
            )
        }
        ("POST", "/fast/v1/chat/completions") => {
            counts.fast += 1;
            write_json(stream, 200, chat_completion("fast", &request.body))
        }
        ("POST", "/slow/v1/chat/completions") => {
            counts.slow += 1;
            write_json(stream, 200, chat_completion("slow", &request.body))
        }
        ("GET", "/__requests") => write_json(stream, 200, serde_json::to_value(counts)?),
        _ => write_json(
            stream,
            404,
            json!({
                "error": {
                    "message": format!("unhandled mock route {} {}", request.method, request.path)
                }
            }),
        ),
    }
}

fn chat_completion(endpoint: &'static str, request_body: &Value) -> Value {
    // Echo the rewritten model and chosen endpoint so the integration test can
    // assert both routing and native OpenAI request construction.
    let model = request_body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    json!({
        "id": format!("chatcmpl-mock-{endpoint}"),
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "mock_endpoint": endpoint,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": format!("routed-to-{endpoint}")
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2
        }
    })
}

fn write_json(stream: &mut TcpStream, status: u16, body: Value) -> ServerResult<()> {
    let body = body.to_string();
    let reason = match status {
        200 => "OK",
        404 => "Not Found",
        _ => "OK",
    };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes())?;
    Ok(())
}

fn read_request(stream: &mut TcpStream) -> ServerResult<CapturedRequest> {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let read = stream.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..read]);
        // Stop once the whole body promised by Content-Length is present.
        if let Some((header_end, content_length)) = request_shape(&bytes) {
            let body_start = header_end + 4;
            if bytes.len() >= body_start + content_length {
                break;
            }
        }
    }

    let (header_end, content_length) =
        request_shape(&bytes).ok_or("request should contain HTTP headers")?;
    let header_text = std::str::from_utf8(&bytes[..header_end])?;
    let body_start = header_end + 4;
    let body_end = body_start + content_length;
    let raw_body = std::str::from_utf8(&bytes[body_start..body_end])?;

    let mut lines = header_text.lines();
    let start_line = lines.next().ok_or("request line missing")?;
    let mut start_parts = start_line.split_whitespace();
    let method = start_parts.next().unwrap_or_default().to_string();
    let path = start_parts.next().unwrap_or_default().to_string();
    let body = if raw_body.is_empty() {
        Value::Null
    } else {
        serde_json::from_str(raw_body)?
    };

    Ok(CapturedRequest { method, path, body })
}

fn request_shape(bytes: &[u8]) -> Option<(usize, usize)> {
    let header_end = find_bytes(bytes, b"\r\n\r\n")?;
    let headers = std::str::from_utf8(&bytes[..header_end]).ok()?;
    let headers = parse_headers(headers);
    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    Some((header_end, content_length))
}

fn parse_headers(headers: &str) -> BTreeMap<String, String> {
    headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.to_ascii_lowercase(), value.trim().to_string()))
        .collect()
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}
