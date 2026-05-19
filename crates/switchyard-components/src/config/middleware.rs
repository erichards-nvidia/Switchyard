// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pipeline-only config for hosts that provide their own backend.

use serde::{Deserialize, Serialize};
use switchyard_core::{MiddlewareBundle, Result};

use super::catalog::ComponentCatalog;
use super::pipeline::PipelineConfig;
use super::resources::BuildResources;
use super::validation::reject_unused_components;

/// Host-owned-backend config that builds request and response middleware only.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiddlewareConfig {
    /// Shared targets and processors available to this middleware pipeline.
    #[serde(flatten)]
    pub components: ComponentCatalog,
    /// Request and response processor order.
    #[serde(flatten)]
    pub pipeline: PipelineConfig,
}

impl MiddlewareConfig {
    /// Creates middleware config from shared components and one pipeline order.
    pub fn new(components: ComponentCatalog, pipeline: PipelineConfig) -> Self {
        Self {
            components,
            pipeline,
        }
    }

    /// Validates the component catalog and one middleware pipeline.
    pub fn validate(&self) -> Result<()> {
        self.components.validate()?;
        self.pipeline
            .validate_with_owner(&self.components, "middleware pipeline")?;
        reject_unused_components(
            "request processor",
            &self.components.request_processors,
            &self.pipeline.request_pipeline,
            "middleware pipeline",
        )?;
        reject_unused_components(
            "response processor",
            &self.components.response_processors,
            &self.pipeline.response_pipeline,
            "middleware pipeline",
        )
    }

    /// Builds request and response pipelines with fresh shared resources.
    pub fn build(&self) -> Result<MiddlewareBundle> {
        self.build_with_resources(&BuildResources::default())
    }

    /// Builds request and response pipelines with caller-owned shared resources.
    pub fn build_with_resources(&self, resources: &BuildResources) -> Result<MiddlewareBundle> {
        self.validate()?;
        self.components
            .build_middleware(&self.pipeline, resources, "middleware pipeline")
    }
}
