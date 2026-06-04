// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config integration for the latency-service backend.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use switchyard_core::{LlmTargetId, Result, SwitchyardError};

use super::health::{EndpointHealth, EndpointHealthStatus};

fn default_poll_interval_secs() -> f64 {
    10.0
}

fn default_poll_timeout_secs() -> f64 {
    5.0
}

fn default_max_retries() -> usize {
    2
}

/// Declarative config for latency-service-aware target routing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LatencyServiceBackendConfig {
    /// Base URL for the external latency service.
    pub latency_service_url: String,
    /// Native LLM targets this backend may select at request time.
    pub targets: Vec<LlmTargetId>,
    /// Seconds between background health polls.
    #[serde(default = "default_poll_interval_secs")]
    pub poll_interval_secs: f64,
    /// Per-poll HTTP timeout in seconds.
    #[serde(default = "default_poll_timeout_secs")]
    pub poll_timeout_secs: f64,
    /// Number of alternate target attempts after the first failed call.
    #[serde(default = "default_max_retries")]
    pub max_retries: usize,
}

impl LatencyServiceBackendConfig {
    /// Creates a latency-service backend config with default polling and retry settings.
    pub fn new(
        latency_service_url: impl Into<String>,
        targets: impl IntoIterator<Item = LlmTargetId>,
    ) -> Self {
        Self {
            latency_service_url: latency_service_url.into(),
            targets: targets.into_iter().collect(),
            poll_interval_secs: default_poll_interval_secs(),
            poll_timeout_secs: default_poll_timeout_secs(),
            max_retries: default_max_retries(),
        }
    }

    pub(crate) fn poll_interval(&self) -> Result<Duration> {
        duration_from_secs(self.poll_interval_secs, "poll_interval_secs")
    }

    pub(crate) fn poll_timeout(&self) -> Result<Duration> {
        duration_from_secs(self.poll_timeout_secs, "poll_timeout_secs")
    }

    pub(crate) fn initial_health(&self) -> Vec<(LlmTargetId, EndpointHealth)> {
        self.targets
            .iter()
            .cloned()
            .map(|target_id| {
                (
                    target_id,
                    EndpointHealth::new(EndpointHealthStatus::Unknown),
                )
            })
            .collect()
    }
}

fn duration_from_secs(value: f64, field: &'static str) -> Result<Duration> {
    if !value.is_finite() || value <= 0.0 {
        return Err(SwitchyardError::InvalidConfig(format!(
            "latency_service {field} must be finite and positive, got {value:?}"
        )));
    }
    Duration::try_from_secs_f64(value).map_err(|error| {
        SwitchyardError::InvalidConfig(format!(
            "latency_service {field} is outside the supported duration range: {error}"
        ))
    })
}
