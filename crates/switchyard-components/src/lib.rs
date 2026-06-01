// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concrete Switchyard implementations built on `switchyard-core`.
//!
//! `switchyard-core` owns traits, wire wrappers, and chain execution.
//! This crate owns built-in implementations: backends, request processors,
//! response processors, and profile configs.

pub mod backends;
pub mod config;
pub mod dimension_collector;
pub mod intake;
pub mod profiles;
pub mod request_processors;
pub mod response_processors;
pub mod stats;
mod telemetry;

#[doc(hidden)]
pub mod __private {
    //! Hidden support items used by exported macros.

    pub use crate::config::__private::ProfilePipelineBuilder;
}

pub use backends::{
    AnthropicNativeBackend, AnthropicNativeBackendConfig, BackendConfig, BackendSelection,
    BackendSelectionReason, EndpointHealth, EndpointHealthStatus, LatencyServiceBackend,
    LatencyServiceBackendConfig, LatencyServiceBackendSelection, LlmTargetBackend, MultiLlmBackend,
    MultiLlmBackendConfig, OpenAiNativeBackend, OpenAiNativeBackendConfig,
    OpenAiPassthroughBackend, StatsLlmBackend, StatsLlmBackendConfig,
};
pub use config::{
    AdvancedProfileConfig, BuildResources, ComponentCatalog, ConfigFormat, GraphConfig,
    PassthroughProfileConfig, ProfileConfig, ProfileConfigSpec, ProfileContext,
    RandomRoutingProfileConfig, RouteConfig, SwitchyardConfig, SwitchyardTable, TargetConfig,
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
    RandomRoutingProcessorConfig, RandomRoutingRequestProcessor,
    RandomRoutingRequestProcessorConfig, RandomRoutingTier, RequestProcessorConfig,
    StatsRequestProcessor, StatsRequestProcessorConfig,
};
pub use response_processors::{
    IntakeResponseProcessor, ResponseProcessorConfig, ResponseSignalCollector,
    StatsResponseProcessor, StatsResponseProcessorConfig,
};
pub use stats::{
    ClassifierStatsSnapshot, CostBreakdown, CostEstimate, LatencyHistogramSnapshot,
    ModelStatsSnapshot, StatsAccumulator, StatsBackendLatency, StatsRequestStart, StatsRouteLabel,
    StatsSnapshot, TierStatsSnapshot, TokenTotals, TokenUsage,
};
