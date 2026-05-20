// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared component catalog for route, middleware, and backend config builders.
//!
//! The catalog lets config files define targets and processors once, then refer
//! to them by ID from routes and backend wrappers.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use switchyard_core::{
    ComponentId, EndpointConfig, EndpointId, LlmTarget, LlmTargetId, RequestPipeline,
    RequestProcessor, ResponsePipeline, ResponseProcessor, Result, SwitchyardError,
};

use super::pipeline::{BuiltPipelines, PipelineConfig};
use super::resources::BuildResources;
use super::target::TargetConfig;
use crate::request_processors::RequestProcessorConfig;
use crate::response_processors::ResponseProcessorConfig;

/// Shared named components referenced by pipeline, route, and backend configs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentCatalog {
    /// Shared endpoint definitions that targets can reference by ID.
    #[serde(
        default,
        rename = "endpoint",
        alias = "endpoints",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub endpoints: BTreeMap<EndpointId, EndpointConfig>,
    /// Target definitions keyed by their stable target IDs.
    #[serde(default, rename = "target", alias = "targets")]
    pub targets: BTreeMap<LlmTargetId, TargetConfig>,
    /// Request processor definitions keyed by component IDs.
    #[serde(default)]
    pub request_processors: BTreeMap<ComponentId, RequestProcessorConfig>,
    /// Response processor definitions keyed by component IDs.
    #[serde(default)]
    pub response_processors: BTreeMap<ComponentId, ResponseProcessorConfig>,
}

impl ComponentCatalog {
    /// Creates a component catalog from named target and processor maps.
    pub fn new(
        targets: BTreeMap<LlmTargetId, TargetConfig>,
        request_processors: BTreeMap<ComponentId, RequestProcessorConfig>,
        response_processors: BTreeMap<ComponentId, ResponseProcessorConfig>,
    ) -> Self {
        Self {
            endpoints: BTreeMap::new(),
            targets,
            request_processors,
            response_processors,
        }
    }

    /// Creates a component catalog with shared endpoint definitions.
    pub fn with_endpoints(
        endpoints: BTreeMap<EndpointId, EndpointConfig>,
        targets: BTreeMap<LlmTargetId, TargetConfig>,
        request_processors: BTreeMap<ComponentId, RequestProcessorConfig>,
        response_processors: BTreeMap<ComponentId, ResponseProcessorConfig>,
    ) -> Self {
        Self {
            endpoints,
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

    /// Looks up one file-facing target config by ID.
    pub(crate) fn target(&self, target_id: &LlmTargetId) -> Result<&TargetConfig> {
        self.targets.get(target_id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("target {target_id} is not configured"))
        })
    }

    /// Resolves a target with shared endpoint values and per-target overrides.
    pub(crate) fn resolved_target(&self, target_id: &LlmTargetId) -> Result<LlmTarget> {
        let target = self.target(target_id)?;
        let endpoint = match &target.endpoint {
            Some(endpoint_id) => {
                // Merge shared endpoint defaults with fields set directly on
                // the target so TOML can avoid repeated endpoint boilerplate.
                let shared = self.endpoints.get(endpoint_id).ok_or_else(|| {
                    SwitchyardError::InvalidConfig(format!(
                        "target {target_id} references unknown endpoint {endpoint_id}"
                    ))
                })?;
                shared.with_overrides(&target.endpoint_overrides())
            }
            None => target.endpoint_overrides(),
        };
        Ok(target.to_runtime_target(target_id.clone(), endpoint))
    }

    /// Resolves all configured targets once for runtime construction.
    pub(crate) fn resolved_targets(&self) -> Result<BTreeMap<LlmTargetId, LlmTarget>> {
        self.targets
            .keys()
            .map(|target_id| {
                self.resolved_target(target_id)
                    .map(|target| (target_id.clone(), target))
            })
            .collect()
    }

    /// Builds each request processor definition once.
    pub(super) fn build_request_processors(
        &self,
        resolved_targets: &BTreeMap<LlmTargetId, LlmTarget>,
    ) -> Result<BTreeMap<ComponentId, Arc<dyn RequestProcessor>>> {
        self.request_processors
            .iter()
            .map(|(id, config)| {
                config
                    .build(self, resolved_targets)
                    .map(|processor| (id.clone(), processor))
            })
            .collect()
    }

    /// Builds each response processor definition once.
    pub(super) fn build_response_processors(
        &self,
        resources: &BuildResources,
    ) -> Result<BTreeMap<ComponentId, Arc<dyn ResponseProcessor>>> {
        self.response_processors
            .iter()
            .map(|(id, config)| {
                config
                    .build(self, resources)
                    .map(|processor| (id.clone(), processor))
            })
            .collect()
    }

    /// Builds request/response pipeline objects from ordered processor IDs.
    pub(super) fn build_pipelines(
        &self,
        pipeline: &PipelineConfig,
        resources: &BuildResources,
        owner: &str,
    ) -> Result<BuiltPipelines> {
        pipeline.validate_with_owner(self, owner)?;

        // Preserve configured processor order exactly; processors can depend on
        // earlier processors stamping context.
        let resolved_targets = self.resolved_targets()?;
        let mut request_processors = Vec::with_capacity(pipeline.request_pipeline.len());
        for id in &pipeline.request_pipeline {
            let config = self.request_processor(id)?;
            request_processors.push(config.build(self, &resolved_targets)?);
        }

        // Response processors run after the backend and share the same resource
        // handles, such as the stats accumulator.
        let mut response_processors = Vec::with_capacity(pipeline.response_pipeline.len());
        for id in &pipeline.response_pipeline {
            let config = self.response_processor(id)?;
            response_processors.push(config.build(self, resources)?);
        }

        Ok(BuiltPipelines::new(
            RequestPipeline::new(request_processors),
            ResponsePipeline::new(response_processors),
        ))
    }

    /// Validates target endpoint references and rejects unused shared endpoints.
    fn validate_target_keys(&self) -> Result<()> {
        let mut referenced_endpoints = BTreeSet::new();
        for (target_id, target) in &self.targets {
            if let Some(endpoint_id) = &target.endpoint {
                if !self.endpoints.contains_key(endpoint_id) {
                    return Err(SwitchyardError::InvalidConfig(format!(
                        "target {target_id} references unknown endpoint {endpoint_id}"
                    )));
                }
                referenced_endpoints.insert(endpoint_id);
            }
        }
        for endpoint_id in self.endpoints.keys() {
            if !referenced_endpoints.contains(endpoint_id) {
                return Err(SwitchyardError::InvalidConfig(format!(
                    "endpoint {endpoint_id} is configured but not referenced by any target"
                )));
            }
        }
        Ok(())
    }

    /// Runs validation for every configured request processor.
    fn validate_request_processors(&self) -> Result<()> {
        for config in self.request_processors.values() {
            config.validate(self)?;
        }
        Ok(())
    }

    /// Runs validation for every configured response processor.
    fn validate_response_processors(&self) -> Result<()> {
        for config in self.response_processors.values() {
            config.validate(self)?;
        }
        Ok(())
    }

    /// Looks up one request processor config by ID.
    fn request_processor(&self, id: &ComponentId) -> Result<&RequestProcessorConfig> {
        self.request_processors.get(id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("request processor {id} is not configured"))
        })
    }

    /// Looks up one response processor config by ID.
    fn response_processor(&self, id: &ComponentId) -> Result<&ResponseProcessorConfig> {
        self.response_processors.get(id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("response processor {id} is not configured"))
        })
    }
}
