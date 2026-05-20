// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config integration for the latency-service backend.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use switchyard_core::{LlmBackend, LlmTarget, LlmTargetId, Result, SwitchyardError};

use super::backend::LatencyServiceBackend;
use super::health::{EndpointHealth, EndpointHealthStatus};
use crate::backends::config::{BackendBuildContext, BackendConfigContext, BackendConfigSpec};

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

pub(crate) struct ResolvedLatencyServiceBackendConfig {
    // Keep the original user-facing config for runtime policy, but resolve the
    // target IDs once so build does not repeat catalog lookups.
    config: LatencyServiceBackendConfig,
    targets: Vec<LlmTarget>,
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

impl BackendConfigSpec for LatencyServiceBackendConfig {
    type Resolved = ResolvedLatencyServiceBackendConfig;

    fn resolve(&self, context: &BackendConfigContext<'_>) -> Result<Self::Resolved> {
        // Validate scalar fields here so bad config fails before any runtime
        // clients or background pollers are constructed.
        if self.targets.is_empty() {
            return Err(SwitchyardError::InvalidConfig(
                "latency_service backend requires at least one target".to_string(),
            ));
        }
        if self.latency_service_url.trim().is_empty() {
            return Err(SwitchyardError::InvalidConfig(
                "latency_service backend requires latency_service_url".to_string(),
            ));
        }
        self.poll_interval()?;
        self.poll_timeout()?;

        Ok(ResolvedLatencyServiceBackendConfig {
            config: self.clone(),
            targets: context.resolve_unique_native_targets("latency_service", &self.targets)?,
        })
    }

    fn build_resolved(
        &self,
        resolved: Self::Resolved,
        context: &BackendBuildContext<'_>,
        _resources: &crate::config::BuildResources,
    ) -> Result<Arc<dyn LlmBackend>> {
        // Each target becomes a normal native backend; latency routing only
        // decides which target ID MultiLlmBackend should call.
        let mut target_backends = Vec::with_capacity(resolved.targets.len());
        for target in resolved.targets {
            target_backends.push(context.build_native_target_backend(target)?);
        }
        Ok(Arc::new(LatencyServiceBackend::new(
            resolved.config,
            target_backends,
        )?))
    }

    fn accepted_targets(
        &self,
        context: &BackendConfigContext<'_>,
    ) -> Result<BTreeSet<LlmTargetId>> {
        let resolved = self.resolve(context)?;
        Ok(resolved
            .targets
            .into_iter()
            .map(|target| target.id)
            .collect())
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
