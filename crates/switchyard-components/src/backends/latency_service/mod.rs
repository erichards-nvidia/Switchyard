// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Latency-service-aware backend routing.
//!
//! The backend owns the control-plane pieces that have to live around a target
//! pool: health polling, tiered endpoint selection, and retrying a failed call
//! on another target. Provider-specific request translation and HTTP calls stay
//! inside the existing native target backends through `MultiLlmBackend`.

mod backend;
mod config;
mod health;
mod selection;

pub use backend::{LatencyServiceBackend, LatencyServiceBackendSelection};
pub use config::LatencyServiceBackendConfig;
pub use health::{EndpointHealth, EndpointHealthStatus};
