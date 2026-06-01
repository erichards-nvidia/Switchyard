// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config shape for one public Switchyard server route.

use serde::{Deserialize, Serialize};
use switchyard_core::{BackendId, ComponentId, Result, SwitchyardError};

use super::catalog::ComponentCatalog;
use super::validation::validate_no_duplicate_refs;

/// Public server route config.
///
/// A route is the server-facing unit selected by the request `model` field.
/// It owns one backend and one request/response processor order.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteConfig {
    /// Backend ID used to execute requests for this route.
    pub backend: BackendId,
    /// Optional human-readable label advertised for this route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Ordered request processor IDs to run before the backend.
    #[serde(default)]
    pub request_pipeline: Vec<ComponentId>,
    /// Ordered response processor IDs to run after the backend.
    #[serde(default)]
    pub response_pipeline: Vec<ComponentId>,
}

impl RouteConfig {
    /// Creates a route with one backend and empty request/response pipelines.
    pub fn new(backend: BackendId) -> Self {
        Self {
            backend,
            display_name: None,
            request_pipeline: Vec::new(),
            response_pipeline: Vec::new(),
        }
    }

    /// Creates a route with one backend and explicit pipeline order.
    pub fn with_pipeline(
        backend: BackendId,
        request_pipeline: impl IntoIterator<Item = ComponentId>,
        response_pipeline: impl IntoIterator<Item = ComponentId>,
    ) -> Self {
        Self {
            backend,
            display_name: None,
            request_pipeline: request_pipeline.into_iter().collect(),
            response_pipeline: response_pipeline.into_iter().collect(),
        }
    }

    /// Creates a route with one backend, explicit pipeline order, and display metadata.
    pub fn with_display_name(
        backend: BackendId,
        request_pipeline: impl IntoIterator<Item = ComponentId>,
        response_pipeline: impl IntoIterator<Item = ComponentId>,
        display_name: impl Into<String>,
    ) -> Self {
        Self {
            backend,
            display_name: Some(display_name.into()),
            request_pipeline: request_pipeline.into_iter().collect(),
            response_pipeline: response_pipeline.into_iter().collect(),
        }
    }

    /// Validates processor references against the shared component catalog.
    pub(crate) fn validate_with_owner(
        &self,
        catalog: &ComponentCatalog,
        owner: &str,
    ) -> Result<()> {
        // Duplicate processors are rejected to avoid accidental double-counting
        // of stats or repeated request mutation.
        validate_no_duplicate_refs("request pipeline processor", &self.request_pipeline)?;
        validate_no_duplicate_refs("response pipeline processor", &self.response_pipeline)?;

        for id in &self.request_pipeline {
            if !catalog.request_processors.contains_key(id) {
                return Err(SwitchyardError::InvalidConfig(format!(
                    "{owner} references unknown request processor {id}"
                )));
            }
        }

        for id in &self.response_pipeline {
            if !catalog.response_processors.contains_key(id) {
                return Err(SwitchyardError::InvalidConfig(format!(
                    "{owner} references unknown response processor {id}"
                )));
            }
        }

        Ok(())
    }
}
