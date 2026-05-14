// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concrete Switchyard implementations built on `switchyard-core`.
//!
//! `switchyard-core` owns traits, wire wrappers, registries, and chain execution.
//! This crate owns built-in implementations: backends, request processors,
//! response processors, and recipes.

pub mod backends;
pub mod intake;
pub mod recipes;
pub mod request_processors;
pub mod response_processors;
pub mod stats;
mod telemetry;

pub use backends::{
    AnthropicNativeBackend, LlmTargetBackend, MultiLlmBackend, MultiLlmBackendSelection,
    MultiLlmSelectionReason, OpenAiNativeBackend, OpenAiPassthroughBackend, StatsLlmBackend,
};
pub use intake::{
    HttpIntakeSink, IntakePayloadBuilder, IntakeQueueFullPolicy, IntakeRequestMetadata,
    IntakeRequestState, IntakeSink, IntakeSinkConfig, RequestMetadata,
};
pub use recipes::{
    RandomRoutingDecision, RandomRoutingEngine, RandomRoutingProcessorConfig, RandomRoutingTier,
};
pub use request_processors::{
    IntakeRequestProcessor, RandomRoutingRequestProcessor, StatsRequestProcessor,
};
pub use response_processors::{IntakeResponseProcessor, StatsResponseProcessor};
pub use stats::{
    ClassifierStatsSnapshot, CostBreakdown, CostEstimate, LatencyHistogramSnapshot,
    ModelStatsSnapshot, StatsAccumulator, StatsBackendLatency, StatsRequestStart, StatsRouteLabel,
    StatsSnapshot, TierStatsSnapshot, TokenTotals, TokenUsage,
};
