// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Health snapshots and polling helpers for latency-service routing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use switchyard_core::{LlmTargetId, Result, SwitchyardError};

use crate::backends::common::build_reqwest_client;

pub(crate) type SharedHealthCache = Arc<RwLock<BTreeMap<LlmTargetId, EndpointHealth>>>;

/// Endpoint states returned by the external Latency Service.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointHealthStatus {
    /// Endpoint is eligible for preferred routing.
    Healthy,
    /// Endpoint can still receive traffic, but only after healthy/unknown pools.
    Degraded,
    /// Endpoint has no current health verdict.
    Unknown,
}

/// Cached health snapshot for one configured target.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointHealth {
    /// Service-reported health status for the endpoint.
    pub status: EndpointHealthStatus,
    /// Optional last observed latency in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_latency_ms: Option<f64>,
}

impl EndpointHealth {
    /// Creates a health snapshot with no latency sample.
    pub fn new(status: EndpointHealthStatus) -> Self {
        Self {
            status,
            last_latency_ms: None,
        }
    }

    /// Creates a health snapshot with a latency sample.
    pub fn with_latency(status: EndpointHealthStatus, last_latency_ms: f64) -> Self {
        Self {
            status,
            last_latency_ms: Some(last_latency_ms),
        }
    }

    pub(crate) fn unknown() -> Self {
        Self::new(EndpointHealthStatus::Unknown)
    }
}

#[derive(Clone)]
pub(crate) struct HealthPoller {
    // Fully-qualified `/v1/endpoints/health` URL derived from config.
    url: String,
    // Configured target IDs are sent as query params and also bound accepted
    // response entries.
    target_ids: Vec<LlmTargetId>,
    // Shared with the backend so reads during request routing are lock-local
    // and do not wait on the HTTP poll path.
    cache: SharedHealthCache,
    client: reqwest::Client,
    poll_interval: Duration,
}

impl HealthPoller {
    pub(crate) fn new(
        latency_service_url: &str,
        target_ids: Vec<LlmTargetId>,
        cache: SharedHealthCache,
        poll_interval: Duration,
        poll_timeout: Duration,
    ) -> Result<Self> {
        if latency_service_url.trim().is_empty() {
            return Err(SwitchyardError::InvalidConfig(
                "latency_service backend requires latency_service_url".to_string(),
            ));
        }
        let url = format!(
            "{}/v1/endpoints/health",
            latency_service_url.trim_end_matches('/')
        );
        Ok(Self {
            url,
            target_ids,
            cache,
            client: build_reqwest_client("LatencyService", Some(poll_timeout.as_secs_f64()))?,
            poll_interval,
        })
    }

    pub(crate) fn poll_interval(&self) -> Duration {
        self.poll_interval
    }

    pub(crate) async fn poll_once(&self) -> Result<()> {
        // The latency service accepts repeated `endpoint_ids` query params so
        // one poll can update the whole routing pool.
        let params = self
            .target_ids
            .iter()
            .map(|target_id| ("endpoint_ids", target_id.as_str()))
            .collect::<Vec<_>>();
        let response = self
            .client
            .get(&self.url)
            .query(&params)
            .send()
            .await
            .map_err(|error| {
                SwitchyardError::Upstream(format!("Latency Service health request failed: {error}"))
            })?;
        let status = response.status();
        if !status.is_success() {
            return Err(SwitchyardError::Upstream(format!(
                "Latency Service health request returned HTTP {status}"
            )));
        }
        let payload = response.json::<HealthResponse>().await.map_err(|error| {
            SwitchyardError::Upstream(format!(
                "Latency Service health response was invalid JSON: {error}"
            ))
        })?;
        self.apply_response(payload)
    }

    fn apply_response(&self, payload: HealthResponse) -> Result<()> {
        let known_ids = self
            .target_ids
            .iter()
            .map(LlmTargetId::as_str)
            .collect::<BTreeSet<_>>();
        let mut cache = self.cache.write();
        for (target_id, health) in payload.endpoint_health {
            // Unknown service IDs are ignored instead of failing the whole poll;
            // this keeps additive service responses backward compatible.
            if known_ids.contains(target_id.as_str()) {
                let parsed_id = LlmTargetId::new(target_id)?;
                cache.insert(parsed_id, health.into());
            }
        }
        Ok(())
    }

    pub(crate) fn reset_to_unknown(&self) {
        let mut cache = self.cache.write();
        for health in cache.values_mut() {
            // Preserve the target set while clearing all preference signals.
            *health = EndpointHealth::unknown();
        }
    }
}

#[derive(Debug, Deserialize)]
struct HealthResponse {
    endpoint_health: BTreeMap<String, HealthEntry>,
}

#[derive(Debug, Deserialize)]
struct HealthEntry {
    status: EndpointHealthStatus,
    #[serde(default)]
    last_latency_ms: Option<f64>,
}

impl From<HealthEntry> for EndpointHealth {
    fn from(entry: HealthEntry) -> Self {
        Self {
            status: entry.status,
            last_latency_ms: entry.last_latency_ms,
        }
    }
}
