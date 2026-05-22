// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concrete Switchyard implementations built on `switchyard-core`.
//!
//! `switchyard-core` owns traits, wire wrappers, and chain execution.
//! This crate owns built-in implementations: backends, request processors,
//! response processors, and recipes.

pub mod backends;
pub mod config;
pub mod dimension_collector;
pub mod intake;
pub mod recipes;
pub mod request_processors;
pub mod response_processors;
pub mod stats;
mod telemetry;

pub use backends::{
    AnthropicNativeBackend, AnthropicNativeBackendConfig, BackendConfig, BackendSelection,
    BackendSelectionReason, EndpointHealth, EndpointHealthStatus, LatencyServiceBackend,
    LatencyServiceBackendConfig, LatencyServiceBackendSelection, LlmTargetBackend, MultiLlmBackend,
    MultiLlmBackendConfig, OpenAiNativeBackend, OpenAiNativeBackendConfig,
    OpenAiPassthroughBackend, StatsLlmBackend, StatsLlmBackendConfig,
};
pub use config::{
    BuildResources, BuiltPipelines, ComponentCatalog, MiddlewareConfig, PipelineConfig,
    RouteConfig, ServedModel, SwitchyardConfig, SwitchyardTable, TargetConfig,
};
pub use dimension_collector::{ContextSignals, DimensionScore, Keywords, ScoringConfig};
pub use intake::{
    HttpIntakeSink, IntakePayloadBuilder, IntakeQueueFullPolicy, IntakeRequestMetadata,
    IntakeRequestState, IntakeSink, IntakeSinkConfig, RequestMetadata,
};
pub use recipes::{
    RandomRoutingDecision, RandomRoutingEngine, RandomRoutingProcessorConfig, RandomRoutingTier,
};
pub use request_processors::{
    DimensionCollector, IntakeRequestProcessor, RandomRoutingRequestProcessor,
    RandomRoutingRequestProcessorConfig, RequestProcessorConfig, StatsRequestProcessor,
    StatsRequestProcessorConfig,
};
pub use response_processors::{
    IntakeResponseProcessor, ResponseProcessorConfig, StatsResponseProcessor,
    StatsResponseProcessorConfig,
};
pub use stats::{
    ClassifierStatsSnapshot, CostBreakdown, CostEstimate, LatencyHistogramSnapshot,
    ModelStatsSnapshot, StatsAccumulator, StatsBackendLatency, StatsRequestStart, StatsRouteLabel,
    StatsSnapshot, TierStatsSnapshot, TokenTotals, TokenUsage,
};
