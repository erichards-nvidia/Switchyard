// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! File-facing target configuration for Switchyard server configs.
//!
//! This stays separate from runtime `LlmTarget` so server-only concerns, such
//! as public exposure, do not leak into backend execution structs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use switchyard_core::{BackendFormat, EndpointConfig, EndpointId, LlmTarget, LlmTargetId, ModelId};

/// File-facing LLM target config.
///
/// The containing map key is the target ID; this value only carries the target
/// properties and optional reference to a shared endpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetConfig {
    /// Exposes this target directly through the server model table.
    ///
    /// When true, both the target ID and upstream model name can be used as
    /// public request model IDs. Keep this opt-in so routers cannot be
    /// bypassed accidentally.
    #[serde(default, skip_serializing_if = "is_false")]
    pub expose: bool,
    /// Optional shared endpoint reference from `[endpoint.<id>]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<EndpointId>,
    /// Upstream model name sent to the provider.
    pub model: ModelId,
    /// Backend wire format used to build the native target backend.
    #[serde(default)]
    pub format: BackendFormat,
    /// Target-local base URL override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Target-local API key override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Target-local timeout override in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<f64>,
    /// Target-local JSON body fields merged into every outbound request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_body: Option<Value>,
    /// Target-local headers attached to every outbound request.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_headers: BTreeMap<String, String>,
}

impl TargetConfig {
    /// Creates target config for tests and programmatic config construction.
    pub fn new(model: ModelId, format: BackendFormat) -> Self {
        Self {
            expose: false,
            endpoint: None,
            model,
            format,
            base_url: None,
            api_key: None,
            timeout_secs: None,
            extra_body: None,
            extra_headers: BTreeMap::new(),
        }
    }

    /// Converts a runtime target into the file-facing config shape.
    pub fn from_target(target: LlmTarget) -> Self {
        Self {
            expose: false,
            endpoint: None,
            model: target.model,
            format: target.format,
            base_url: target.endpoint.base_url,
            api_key: target.endpoint.api_key,
            timeout_secs: target.endpoint.timeout_secs,
            extra_body: target.extra_body,
            extra_headers: target.extra_headers,
        }
    }

    /// Returns the endpoint fields this target overrides from a shared endpoint.
    pub(crate) fn endpoint_overrides(&self) -> EndpointConfig {
        EndpointConfig {
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
            timeout_secs: self.timeout_secs,
        }
    }

    /// Resolves this file-facing config into the runtime target used by backends.
    pub(crate) fn to_runtime_target(
        &self,
        target_id: LlmTargetId,
        endpoint: EndpointConfig,
    ) -> LlmTarget {
        LlmTarget {
            id: target_id,
            model: self.model.clone(),
            format: self.format,
            endpoint,
            extra_body: self.extra_body.clone(),
            extra_headers: self.extra_headers.clone(),
        }
    }
}

// Serde helper used to keep default `expose = false` out of serialized configs.
fn is_false(value: &bool) -> bool {
    !*value
}
