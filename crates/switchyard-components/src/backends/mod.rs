// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Built-in backend implementations.

pub mod anthropic;
mod common;
pub mod config;
mod context_overflow;
pub mod latency_service;
pub mod multi;
pub mod openai;
mod selection;
pub mod stats;

pub use anthropic::{AnthropicNativeBackend, AnthropicNativeBackendConfig};
pub use config::BackendConfig;
pub use latency_service::{
    EndpointHealth, EndpointHealthStatus, LatencyServiceBackend, LatencyServiceBackendConfig,
    LatencyServiceBackendSelection,
};
pub use multi::{LlmTargetBackend, MultiLlmBackend, MultiLlmBackendConfig};
pub use openai::{OpenAiNativeBackend, OpenAiNativeBackendConfig, OpenAiPassthroughBackend};
pub use selection::{BackendSelection, BackendSelectionReason};
pub use stats::{StatsLlmBackend, StatsLlmBackendConfig};
