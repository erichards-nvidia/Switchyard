// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use switchyard_core::{
    ComponentId, LlmTarget, LlmTargetId, MiddlewareBundle, RequestPipeline, ResponsePipeline,
    Result, SwitchyardError,
};

use super::pipeline::PipelineConfig;
use super::resources::BuildResources;
use crate::request_processors::RequestProcessorConfig;
use crate::response_processors::ResponseProcessorConfig;

/// Shared named components referenced by pipeline, chain, and backend configs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentCatalog {
    #[serde(default)]
    pub targets: BTreeMap<LlmTargetId, LlmTarget>,
    #[serde(default)]
    pub request_processors: BTreeMap<ComponentId, RequestProcessorConfig>,
    #[serde(default)]
    pub response_processors: BTreeMap<ComponentId, ResponseProcessorConfig>,
}

impl ComponentCatalog {
    /// Creates a component catalog from named target and processor maps.
    pub fn new(
        targets: BTreeMap<LlmTargetId, LlmTarget>,
        request_processors: BTreeMap<ComponentId, RequestProcessorConfig>,
        response_processors: BTreeMap<ComponentId, ResponseProcessorConfig>,
    ) -> Self {
        Self {
            targets,
            request_processors,
            response_processors,
        }
    }

    /// Validates catalog-local invariants and component-local invariants.
    pub fn validate(&self) -> Result<()> {
        self.validate_target_keys()?;
        self.validate_request_processors()?;
        self.validate_response_processors()
    }

    pub(crate) fn target(&self, target_id: &LlmTargetId) -> Result<&LlmTarget> {
        self.targets.get(target_id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("target {target_id} is not configured"))
        })
    }

    pub(super) fn build_middleware(
        &self,
        pipeline: &PipelineConfig,
        resources: &BuildResources,
        owner: &str,
    ) -> Result<MiddlewareBundle> {
        pipeline.validate_with_owner(self, owner)?;

        let mut request_processors = Vec::with_capacity(pipeline.request_pipeline.len());
        for id in &pipeline.request_pipeline {
            let config = self.request_processor(id)?;
            request_processors.push(config.build(self)?);
        }

        let mut response_processors = Vec::with_capacity(pipeline.response_pipeline.len());
        for id in &pipeline.response_pipeline {
            let config = self.response_processor(id)?;
            response_processors.push(config.build(self, resources)?);
        }

        Ok(MiddlewareBundle {
            request_pipeline: RequestPipeline::new(request_processors),
            response_pipeline: ResponsePipeline::new(response_processors),
            model_entries: Vec::new(),
        })
    }

    fn validate_target_keys(&self) -> Result<()> {
        for (target_id, target) in &self.targets {
            if target_id != &target.id {
                return Err(SwitchyardError::InvalidConfig(format!(
                    "target map key {target_id} does not match target id {}",
                    target.id
                )));
            }
        }
        Ok(())
    }

    fn validate_request_processors(&self) -> Result<()> {
        for config in self.request_processors.values() {
            config.validate(self)?;
        }
        Ok(())
    }

    fn validate_response_processors(&self) -> Result<()> {
        for config in self.response_processors.values() {
            config.validate(self)?;
        }
        Ok(())
    }

    fn request_processor(&self, id: &ComponentId) -> Result<&RequestProcessorConfig> {
        self.request_processors.get(id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("request processor {id} is not configured"))
        })
    }

    fn response_processor(&self, id: &ComponentId) -> Result<&ResponseProcessorConfig> {
        self.response_processors.get(id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("response processor {id} is not configured"))
        })
    }
}
