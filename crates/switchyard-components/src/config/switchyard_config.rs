// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed server config that builds named routes and opt-in direct targets.
//!
//! The config owns validation before runtime construction so the Axum server can
//! serve from a validated `SwitchyardTable` without repeating config checks.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use switchyard_core::{
    BackendId, ComponentId, LlmTargetId, ModelId, RequestProcessor, ResponseProcessor, Result,
    Switchyard, SwitchyardError,
};

use super::catalog::ComponentCatalog;
use super::implicit_routes::implicit_target_routes;
use super::resources::BuildResources;
use super::route::RouteConfig;
use super::table::SwitchyardTable;
use super::validation::reject_unused_components_in_set;
use crate::backends::{
    config::{build_native_backend_for_target, validate_native_backend_for_target},
    BackendConfig, StatsLlmBackend,
};
use crate::request_processors::{RequestProcessorConfig, StatsRequestProcessor};
use crate::response_processors::{ResponseProcessorConfig, StatsResponseProcessor};

/// Complete typed config for named routes plus directly addressable targets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchyardConfig {
    /// Shared targets and processors referenced by routes and backends.
    #[serde(flatten)]
    pub components: ComponentCatalog,
    /// Backend definitions keyed by backend ID.
    #[serde(default)]
    pub backends: BTreeMap<BackendId, BackendConfig>,
    /// Public route definitions keyed by request model/profile ID.
    #[serde(default, rename = "route")]
    pub routes: BTreeMap<ModelId, RouteConfig>,
}

impl SwitchyardConfig {
    /// Creates a server config with one named route and no configured components.
    pub fn new(route_id: ModelId, route: RouteConfig) -> Self {
        Self {
            components: ComponentCatalog::default(),
            backends: BTreeMap::new(),
            routes: BTreeMap::from([(route_id, route)]),
        }
    }

    /// Validates component references and config-local invariants.
    pub fn validate(&self) -> Result<()> {
        self.components.validate()?;
        self.validate_routes()?;
        self.validate_backends()?;
        self.validate_direct_target_exports()
    }

    /// Builds a runnable named route table with fresh shared resources.
    pub fn build(&self) -> Result<SwitchyardTable> {
        self.build_with_resources(&BuildResources::default())
    }

    /// Builds a runnable named route table with caller-owned shared resources.
    pub fn build_with_resources(&self, resources: &BuildResources) -> Result<SwitchyardTable> {
        self.validate()?;

        let request_stats = self.uses_request_stats();
        let backend_stats = self.uses_backend_stats();
        let response_stats = self.uses_response_stats();
        let mut table = SwitchyardTable::with_resources(resources.clone())
            .with_stats_enabled(backend_stats || response_stats);
        for (route_id, route) in &self.routes {
            let switchyard = self.build_route(route, resources)?;
            table.insert(route_id.clone(), switchyard)?;
        }
        // Direct target routes are explicit opt-ins because they bypass route
        // processors such as random routing and classifier routing.
        for (target_id, target_config) in &self.components.targets {
            if !target_config.expose {
                continue;
            }
            let target = self.components.resolved_target(target_id)?;
            let switchyard = self.build_direct_target_route(
                target_id,
                resources,
                request_stats,
                backend_stats,
                response_stats,
            )?;
            for route in implicit_target_routes(target_id, &target.model)? {
                table.insert_model_entry(route.model, switchyard.clone())?;
            }
        }
        Ok(table)
    }

    /// Builds one configured route by ID with caller-owned shared resources.
    pub fn build_route_with_resources(
        &self,
        route_id: &ModelId,
        resources: &BuildResources,
    ) -> Result<Switchyard> {
        self.validate()?;
        let route = self.route(route_id)?;
        self.build_route(route, resources)
    }

    /// Builds the configured route pipeline and attaches the selected backend.
    fn build_route(&self, route: &RouteConfig, resources: &BuildResources) -> Result<Switchyard> {
        let middleware =
            self.components
                .build_middleware(&route.pipeline, resources, "route pipeline")?;
        let backend = self.backend(&route.backend)?.build(
            &route.backend,
            &self.components,
            &self.backends,
            resources,
        )?;
        Ok(Switchyard::builder()
            .request_pipeline(middleware.request_pipeline)
            .backend(backend)
            .response_pipeline(middleware.response_pipeline)
            .build())
    }

    /// Builds the minimal direct target path used by `target.expose = true`.
    fn build_direct_target_route(
        &self,
        target_id: &LlmTargetId,
        resources: &BuildResources,
        request_stats: bool,
        backend_stats: bool,
        response_stats: bool,
    ) -> Result<Switchyard> {
        let target = self.components.resolved_target(target_id)?;
        let mut backend = build_native_backend_for_target(&target)?;
        // Preserve shared stats semantics for direct target calls without
        // running router-specific request processors.
        if backend_stats {
            backend = Arc::new(StatsLlmBackend::new(
                backend,
                resources.stats_accumulator().clone(),
            ));
        }

        let mut request_processors: Vec<Arc<dyn RequestProcessor>> = Vec::new();
        if request_stats {
            request_processors.push(Arc::new(StatsRequestProcessor));
        }

        let mut response_processors: Vec<Arc<dyn ResponseProcessor>> = Vec::new();
        if response_stats {
            response_processors.push(Arc::new(StatsResponseProcessor::new(
                resources.stats_accumulator().clone(),
            )));
        }

        Ok(Switchyard::new(
            request_processors,
            backend,
            response_processors,
        ))
    }

    /// Detects whether any route pipeline uses request-side stats.
    fn uses_request_stats(&self) -> bool {
        self.components
            .request_processors
            .values()
            .any(|processor| matches!(processor, RequestProcessorConfig::Stats(_)))
    }

    /// Detects whether any route pipeline uses response-side stats.
    fn uses_response_stats(&self) -> bool {
        self.components
            .response_processors
            .values()
            .any(|processor| matches!(processor, ResponseProcessorConfig::Stats(_)))
    }

    /// Detects whether any configured backend wraps calls with stats.
    fn uses_backend_stats(&self) -> bool {
        self.backends
            .values()
            .any(|backend| matches!(backend, BackendConfig::Stats(_)))
    }

    /// Validates route references and rejects unused route-owned components.
    fn validate_routes(&self) -> Result<()> {
        if self.routes.is_empty() {
            return Err(SwitchyardError::InvalidConfig(
                "at least one route must be configured".to_string(),
            ));
        }

        for (route_id, route) in &self.routes {
            if !self.backends.contains_key(&route.backend) {
                return Err(SwitchyardError::InvalidConfig(format!(
                    "route {route_id} references unknown backend {}",
                    route.backend
                )));
            }
            route
                .pipeline
                .validate_with_owner(&self.components, &format!("route {route_id}"))?;
            self.validate_route_target_selection(route_id, route)?;
        }

        let request_refs = self.referenced_request_processors();
        reject_unused_components_in_set(
            "request processor",
            &self.components.request_processors,
            &request_refs,
            "routes",
        )?;

        let response_refs = self.referenced_response_processors();
        reject_unused_components_in_set(
            "response processor",
            &self.components.response_processors,
            &response_refs,
            "routes",
        )?;

        let backend_refs = self.referenced_backends();
        reject_unused_components_in_set("backend", &self.backends, &backend_refs, "routes")
    }

    /// Returns every request processor referenced by a configured route.
    fn referenced_request_processors(&self) -> BTreeSet<&ComponentId> {
        self.routes
            .values()
            .flat_map(|route| route.pipeline.request_pipeline.iter())
            .collect()
    }

    /// Returns every response processor referenced by a configured route.
    fn referenced_response_processors(&self) -> BTreeSet<&ComponentId> {
        self.routes
            .values()
            .flat_map(|route| route.pipeline.response_pipeline.iter())
            .collect()
    }

    /// Returns every backend reachable from a configured route.
    fn referenced_backends(&self) -> BTreeSet<&BackendId> {
        let mut refs = BTreeSet::new();
        for route in self.routes.values() {
            self.collect_backend_refs(&route.backend, &mut refs);
        }
        refs
    }

    /// Ensures route processors can only select targets accepted by the backend.
    fn validate_route_target_selection(
        &self,
        route_id: &ModelId,
        route: &RouteConfig,
    ) -> Result<()> {
        let backend = self.backend(&route.backend)?;
        let accepted_targets =
            backend.accepted_targets(&route.backend, &self.components, &self.backends)?;

        for processor_id in &route.pipeline.request_pipeline {
            let processor = self
                .components
                .request_processors
                .get(processor_id)
                .ok_or_else(|| {
                    SwitchyardError::InvalidConfig(format!(
                        "route {route_id} references unknown request processor {processor_id}"
                    ))
                })?;

            for selected_target in processor.selected_targets() {
                if !accepted_targets.contains(selected_target) {
                    return Err(SwitchyardError::InvalidConfig(format!(
                        "route {route_id} request processor {processor_id} can select target {selected_target}, but backend {} accepts: {}",
                        route.backend,
                        format_target_set(&accepted_targets),
                    )));
                }
            }
        }
        Ok(())
    }

    /// Walks nested backend references such as stats wrappers.
    fn collect_backend_refs<'a>(
        &'a self,
        backend_id: &'a BackendId,
        refs: &mut BTreeSet<&'a BackendId>,
    ) {
        if !refs.insert(backend_id) {
            return;
        }
        let Some(config) = self.backends.get(backend_id) else {
            return;
        };
        for referenced in config.referenced_backends() {
            self.collect_backend_refs(referenced, refs);
        }
    }

    /// Looks up one configured route by public model/profile ID.
    fn route(&self, id: &ModelId) -> Result<&RouteConfig> {
        self.routes
            .get(id)
            .ok_or_else(|| SwitchyardError::ModelNotFound { model: id.clone() })
    }

    /// Delegates backend-specific validation to each backend config.
    fn validate_backends(&self) -> Result<()> {
        for (backend_id, config) in &self.backends {
            config.validate(backend_id, &self.components, &self.backends)?;
        }
        Ok(())
    }

    /// Ensures exposed direct target IDs and model names are unambiguous.
    fn validate_direct_target_exports(&self) -> Result<()> {
        let mut owners = BTreeMap::new();
        for route_id in self.routes.keys() {
            owners.insert(route_id.clone(), format!("route {route_id}"));
        }
        // Only exposed targets become public model table entries, so only those
        // targets can collide with named routes or each other.
        for (target_id, target_config) in &self.components.targets {
            if !target_config.expose {
                continue;
            }
            let target = self.components.resolved_target(target_id)?;
            validate_native_backend_for_target(&target, "direct target")?;
            for route in implicit_target_routes(target_id, &target.model)? {
                let owner = format!("target {target_id}");
                if let Some(existing) = owners.insert(route.model.model_id.clone(), owner) {
                    return Err(SwitchyardError::InvalidConfig(format!(
                        "target {target_id} public {} {} conflicts with {existing}",
                        route.public_kind, route.model.model_id,
                    )));
                }
            }
        }
        Ok(())
    }

    /// Looks up one backend config by ID.
    fn backend(&self, id: &BackendId) -> Result<&BackendConfig> {
        self.backends.get(id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("backend {id} is not configured"))
        })
    }
}

// Formats accepted target sets for validation errors.
fn format_target_set(targets: &BTreeSet<LlmTargetId>) -> String {
    if targets.is_empty() {
        return "none".to_string();
    }
    targets
        .iter()
        .map(LlmTargetId::as_str)
        .collect::<Vec<_>>()
        .join(", ")
}
