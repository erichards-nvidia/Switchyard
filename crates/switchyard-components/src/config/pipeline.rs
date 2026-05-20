// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config shape for request and response processor ordering.
//!
//! Pipeline config only stores ordered component IDs; component definitions stay
//! in the shared catalog so many routes can reuse the same processors.

use serde::{Deserialize, Serialize};
use switchyard_core::{ComponentId, RequestPipeline, ResponsePipeline, Result, SwitchyardError};

use super::catalog::ComponentCatalog;
use super::validation::validate_no_duplicate_refs;

/// Request and response processor order for one route or host-owned backend.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineConfig {
    /// Ordered request processor IDs to run before the backend.
    #[serde(default)]
    pub request_pipeline: Vec<ComponentId>,
    /// Ordered response processor IDs to run after the backend.
    #[serde(default)]
    pub response_pipeline: Vec<ComponentId>,
}

impl PipelineConfig {
    /// Creates a pipeline config from ordered processor references.
    pub fn new(
        request_pipeline: impl IntoIterator<Item = ComponentId>,
        response_pipeline: impl IntoIterator<Item = ComponentId>,
    ) -> Self {
        Self {
            request_pipeline: request_pipeline.into_iter().collect(),
            response_pipeline: response_pipeline.into_iter().collect(),
        }
    }

    /// Validates pipeline references against a component catalog.
    pub fn validate(&self, catalog: &ComponentCatalog) -> Result<()> {
        self.validate_with_owner(catalog, "pipeline")
    }

    /// Validates references with an owner label for actionable error messages.
    pub(super) fn validate_with_owner(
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

/// Runtime request and response pipelines built from a `MiddlewareConfig`.
#[derive(Clone, Default)]
pub struct BuiltPipelines {
    /// Request processors ready to run before a caller-owned backend.
    pub request_pipeline: RequestPipeline,
    /// Response processors ready to run after a caller-owned backend.
    pub response_pipeline: ResponsePipeline,
}

impl BuiltPipelines {
    /// Creates runtime pipelines from prebuilt request and response chains.
    pub fn new(request_pipeline: RequestPipeline, response_pipeline: ResponsePipeline) -> Self {
        Self {
            request_pipeline,
            response_pipeline,
        }
    }
}
