// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-processor adapter for the context-signal extractor.
//!
//! Thin wrapper around [`crate::dimension_collector::extract_signals`].
//! The pure logic lives in [`crate::dimension_collector`]; this file is
//! the chain entry point — it pulls the user prompt out of `ChatRequest`,
//! lowercases it once, hands off to the extractor, and stamps the
//! resulting [`ContextSignals`] into `ProxyContext` via the typed
//! extensions bag.

use async_trait::async_trait;
use serde_json::Value;
use switchyard_core::{ChatRequest, ProxyContext, RequestProcessor, Result};

use crate::dimension_collector::{extract_signals, ContextSignals, ScoringConfig};

/// Populates `ProxyContext` with scored dimensions extracted from the prompt.
///
/// Read by downstream estimators (LLM classifier, future rules
/// estimator) via `ctx.get::<ContextSignals>()`.
#[derive(Clone, Debug, Default)]
pub struct DimensionCollector {
    config: ScoringConfig,
}

impl DimensionCollector {
    /// Construct a collector with an explicit scoring config.
    pub fn new(config: ScoringConfig) -> Self {
        Self { config }
    }

    /// Returns the underlying scoring config (for tests / introspection).
    pub fn config(&self) -> &ScoringConfig {
        &self.config
    }
}

#[async_trait]
impl RequestProcessor for DimensionCollector {
    async fn process(&self, ctx: &mut ProxyContext, request: ChatRequest) -> Result<ChatRequest> {
        let prompt = extract_user_prompt(&request).unwrap_or_default();
        let lower = prompt.to_lowercase();
        let signals = extract_signals(&prompt, &lower, &self.config);
        ctx.insert::<ContextSignals>(signals);
        Ok(request)
    }
}

/// Extract a single concatenated user-text blob from any inbound `ChatRequest`.
///
/// Looks at the request body's `messages` array (OpenAI chat / Anthropic
/// messages) or `input` field (OpenAI responses) and concatenates all
/// string user content. Tool calls, role-system messages, and structured
/// content blocks are intentionally ignored — they're either non-user
/// signal or handled by the upcoming dedicated scorers.
fn extract_user_prompt(request: &ChatRequest) -> Option<String> {
    let body = request.body();
    let object = body.as_object()?;

    if let Some(messages) = object.get("messages").and_then(Value::as_array) {
        let collected = collect_user_text_from_messages(messages);
        if !collected.is_empty() {
            return Some(collected);
        }
    }

    if let Some(input) = object.get("input") {
        match input {
            Value::String(text) => return Some(text.clone()),
            Value::Array(items) => {
                let collected = collect_user_text_from_messages(items);
                if !collected.is_empty() {
                    return Some(collected);
                }
            }
            _ => {}
        }
    }

    None
}

fn collect_user_text_from_messages(messages: &[Value]) -> String {
    let mut chunks: Vec<String> = Vec::new();
    for message in messages {
        let Some(object) = message.as_object() else {
            continue;
        };
        let role = object.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "user" {
            continue;
        }
        match object.get("content") {
            Some(Value::String(text)) => chunks.push(text.clone()),
            Some(Value::Array(parts)) => {
                for part in parts {
                    if let Some(text) = part
                        .as_object()
                        .and_then(|p| p.get("text"))
                        .and_then(Value::as_str)
                    {
                        chunks.push(text.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    chunks.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dimension_collector::Keywords;
    use serde_json::json;

    #[tokio::test]
    async fn stamps_context_signals_into_proxy_context() {
        let collector = DimensionCollector::new(ScoringConfig {
            code_keywords: Keywords::new(["def", "class"]),
            ..ScoringConfig::default()
        });

        let request = ChatRequest::openai_chat(json!({
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "you are a helpful assistant"},
                {"role": "user", "content": "def hello(): class Foo: pass"},
            ],
        }));

        let mut ctx = ProxyContext::new();
        let _ = collector
            .process(&mut ctx, request)
            .await
            .expect("process ok");

        let signals = ctx
            .get::<ContextSignals>()
            .expect("ContextSignals stamped into context");
        assert_eq!(signals.dimensions.len(), 15);
        let code_presence = signals
            .dimensions
            .iter()
            .find(|dim| dim.name == "codePresence")
            .expect("codePresence dimension present");
        assert_eq!(code_presence.score, 1.0);
    }

    #[tokio::test]
    async fn handles_request_with_no_user_content_gracefully() {
        let collector = DimensionCollector::default();
        let request = ChatRequest::openai_chat(json!({
            "model": "test-model",
            "messages": [{"role": "system", "content": "only system"}],
        }));

        let mut ctx = ProxyContext::new();
        collector
            .process(&mut ctx, request)
            .await
            .expect("process ok");

        let signals = ctx.get::<ContextSignals>().expect("signals stamped");
        // Empty user prompt → 0 estimated tokens → tokenCount fires as "short".
        assert_eq!(signals.token_count_estimate, 0);
    }
}
