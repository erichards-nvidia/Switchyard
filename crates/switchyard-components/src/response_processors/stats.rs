// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response-side stats processor.

use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use switchyard_core::{BoxResponseStream, ChatResponse, ProxyContext, ResponseProcessor, Result};

use super::config::ResponseProcessorConfigSpec;
use crate::config::{BuildResources, ComponentCatalog};
use crate::stats::{
    openai_chat_usage_from_stream_event, openai_responses_usage_from_stream_event,
    selected_stats_model, selected_stats_tier, usage_from_body, AnthropicStreamUsage,
    StatsAccumulator, StatsBackendLatency, StatsRequestStart, TokenUsage,
};

/// Declarative config for the response-side stats processor.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatsResponseProcessorConfig {}

impl ResponseProcessorConfigSpec for StatsResponseProcessorConfig {
    fn build(
        &self,
        _components: &ComponentCatalog,
        resources: &BuildResources,
    ) -> Result<Arc<dyn ResponseProcessor>> {
        Ok(Arc::new(StatsResponseProcessor::new(
            resources.stats_accumulator().clone(),
        )))
    }
}

/// Records token usage, total latency, and routing overhead.
#[derive(Clone, Debug)]
pub struct StatsResponseProcessor {
    accumulator: StatsAccumulator,
}

impl StatsResponseProcessor {
    /// Creates a response processor sharing the supplied accumulator.
    pub fn new(accumulator: StatsAccumulator) -> Self {
        Self { accumulator }
    }

    /// Returns the shared accumulator.
    pub fn accumulator(&self) -> &StatsAccumulator {
        &self.accumulator
    }
}

#[async_trait]
impl ResponseProcessor for StatsResponseProcessor {
    async fn process(
        &self,
        ctx: &mut ProxyContext,
        response: ChatResponse,
    ) -> Result<ChatResponse> {
        let model = selected_stats_model(ctx, None);
        let tier = selected_stats_tier(ctx);
        let started_at = ctx.get::<StatsRequestStart>().copied();
        let backend_latency = ctx.get::<StatsBackendLatency>().copied();

        match response {
            ChatResponse::OpenAiCompletion(response) => {
                record_usage(
                    &self.accumulator,
                    &model,
                    usage_from_body(response.body()),
                    started_at,
                    backend_latency,
                    tier.as_deref(),
                )?;
                Ok(ChatResponse::OpenAiCompletion(response))
            }
            ChatResponse::OpenAiResponsesCompletion(response) => {
                record_usage(
                    &self.accumulator,
                    &model,
                    usage_from_body(response.body()),
                    started_at,
                    backend_latency,
                    tier.as_deref(),
                )?;
                Ok(ChatResponse::OpenAiResponsesCompletion(response))
            }
            ChatResponse::AnthropicCompletion(response) => {
                record_usage(
                    &self.accumulator,
                    &model,
                    usage_from_body(response.body()),
                    started_at,
                    backend_latency,
                    tier.as_deref(),
                )?;
                Ok(ChatResponse::AnthropicCompletion(response))
            }
            ChatResponse::OpenAiStream(stream) => {
                Ok(ChatResponse::OpenAiStream(wrap_openai_chat_stream(
                    stream,
                    self.accumulator.clone(),
                    model,
                    started_at,
                    backend_latency,
                    tier,
                )))
            }
            ChatResponse::OpenAiResponsesStream(stream) => Ok(ChatResponse::OpenAiResponsesStream(
                wrap_openai_responses_stream(
                    stream,
                    self.accumulator.clone(),
                    model,
                    started_at,
                    backend_latency,
                    tier,
                ),
            )),
            ChatResponse::AnthropicStream(stream) => {
                Ok(ChatResponse::AnthropicStream(wrap_anthropic_stream(
                    stream,
                    self.accumulator.clone(),
                    model,
                    started_at,
                    backend_latency,
                    tier,
                )))
            }
        }
    }
}

fn wrap_openai_chat_stream(
    mut stream: BoxResponseStream,
    accumulator: StatsAccumulator,
    model: String,
    started_at: Option<StatsRequestStart>,
    backend_latency: Option<StatsBackendLatency>,
    tier: Option<String>,
) -> BoxResponseStream {
    Box::pin(try_stream! {
        let mut committed = false;
        while let Some(event) = stream.next().await {
            let event = event?;
            if !committed {
                if let Some(usage) = openai_chat_usage_from_stream_event(&event) {
                    log_stream_record_result(record_usage(
                        &accumulator,
                        &model,
                        usage,
                        started_at,
                        backend_latency,
                        tier.as_deref(),
                    ), &model);
                    committed = true;
                }
            }
            yield event;
        }
    })
}

fn wrap_openai_responses_stream(
    mut stream: BoxResponseStream,
    accumulator: StatsAccumulator,
    model: String,
    started_at: Option<StatsRequestStart>,
    backend_latency: Option<StatsBackendLatency>,
    tier: Option<String>,
) -> BoxResponseStream {
    Box::pin(try_stream! {
        let mut committed = false;
        while let Some(event) = stream.next().await {
            let event = event?;
            if !committed {
                if let Some(usage) = openai_responses_usage_from_stream_event(&event) {
                    log_stream_record_result(record_usage(
                        &accumulator,
                        &model,
                        usage,
                        started_at,
                        backend_latency,
                        tier.as_deref(),
                    ), &model);
                    committed = true;
                }
            }
            yield event;
        }
    })
}

fn wrap_anthropic_stream(
    mut stream: BoxResponseStream,
    accumulator: StatsAccumulator,
    model: String,
    started_at: Option<StatsRequestStart>,
    backend_latency: Option<StatsBackendLatency>,
    tier: Option<String>,
) -> BoxResponseStream {
    Box::pin(try_stream! {
        let mut stream_usage = AnthropicStreamUsage::default();
        while let Some(event) = stream.next().await {
            let event = event?;
            if let Some(usage) = stream_usage.observe(&event) {
                log_stream_record_result(record_usage(
                    &accumulator,
                    &model,
                    usage,
                    started_at,
                    backend_latency,
                    tier.as_deref(),
                ), &model);
            }
            yield event;
        }
    })
}

fn log_stream_record_result(result: Result<()>, model: &str) {
    if let Err(error) = result {
        tracing::warn!(
            error = %error,
            model = %model,
            "failed to record stream usage"
        );
    }
}

fn record_usage(
    accumulator: &StatsAccumulator,
    model: &str,
    usage: TokenUsage,
    started_at: Option<StatsRequestStart>,
    backend_latency: Option<StatsBackendLatency>,
    tier: Option<&str>,
) -> Result<()> {
    let total_latency_ms = started_at.map(StatsRequestStart::elapsed_ms);
    let backend_latency_ms = backend_latency.map(StatsBackendLatency::as_millis_f64);
    let routing_overhead_ms =
        total_latency_ms
            .zip(backend_latency_ms)
            .map(|(total_latency_ms, backend_latency_ms)| {
                (total_latency_ms - backend_latency_ms).max(0.0)
            });
    accumulator.record_usage(
        model.to_string(),
        usage,
        total_latency_ms,
        routing_overhead_ms,
        tier,
    )
}
