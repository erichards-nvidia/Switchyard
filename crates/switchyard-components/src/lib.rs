// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concrete Switchyard implementations built on `switchyard-core`.
//!
//! `switchyard-core` owns traits, wire wrappers, and chain execution.
//! This crate owns built-in implementations: backends, request processors, and
//! response processors. Declarative graph/profile config is intentionally not
//! exposed here while components-v2 explores the flatter profile-owned design.

pub mod backends;
pub mod dimension_collector;
pub mod intake;
pub mod request_processors;
pub mod response_processors;
pub mod stats;
mod telemetry;

pub use backends::{
    AnthropicNativeBackend, BackendSelection, BackendSelectionReason, EndpointHealth,
    EndpointHealthStatus, LatencyServiceBackend, LatencyServiceBackendConfig,
    LatencyServiceBackendSelection, LlmTargetBackend, MultiLlmBackend, OpenAiNativeBackend,
    OpenAiPassthroughBackend, StatsLlmBackend,
};
pub use dimension_collector::{
    extract_tool_signals, ContextSignals, DimensionScore, Keywords, ResponseFlag, ResponseSignals,
    ScoringConfig, ToolResultSignal,
};
pub use intake::{
    HttpIntakeSink, IntakePayloadBuilder, IntakeQueueFullPolicy, IntakeRequestMetadata,
    IntakeRequestState, IntakeSink, IntakeSinkConfig, RequestMetadata,
};
pub use request_processors::{
    DimensionCollector, IntakeRequestProcessor, RandomRoutingDecision, RandomRoutingEngine,
    RandomRoutingProcessorConfig, RandomRoutingRequestProcessor, RandomRoutingTier,
    StatsRequestProcessor,
};
pub use response_processors::{
    IntakeResponseProcessor, ResponseSignalCollector, StatsResponseProcessor,
};
pub use stats::{
    ClassifierStatsSnapshot, CostBreakdown, CostEstimate, LatencyHistogramSnapshot,
    ModelStatsSnapshot, StatsAccumulator, StatsBackendLatency, StatsRequestStart, StatsRouteLabel,
    StatsSnapshot, TierStatsSnapshot, TokenTotals, TokenUsage,
};
