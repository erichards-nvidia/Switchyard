// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Detailed component graph config compiled from user-facing profiles.
//!
//! `GraphConfig` is the lower-level shape that knows exact routes, processors,
//! backends, and target exports. User-facing configs should normally compile
//! into this type instead of asking operators to write it directly.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use switchyard_core::{
    BackendId, ComponentId, EndpointConfig, EndpointId, LlmBackend, LlmTarget, LlmTargetId,
    ModelId, Profile, ProfileId, RequestPipeline, RequestProcessor, ResponsePipeline,
    ResponseProcessor, Result, SwitchyardError,
};

use super::catalog::ComponentCatalog;
use super::implicit_routes::implicit_target_routes;
use super::resources::BuildResources;
use super::route::RouteConfig;
use super::table::SwitchyardTable;
use super::target::TargetConfig;
use super::validation::reject_unused_components_in_set;
use crate::backends::{
    config::{
        build_native_backend_for_target, validate_native_backend_for_target, BackendBuildCache,
    },
    BackendConfig, StatsLlmBackend,
};
use crate::request_processors::{RequestProcessorConfig, StatsRequestProcessor};
use crate::response_processors::{ResponseProcessorConfig, StatsResponseProcessor};

/// Complete detailed graph config for named routes plus directly addressable targets.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphConfig {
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

impl GraphConfig {
    /// Creates an empty graph config suitable for profile expansion.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Creates a detailed graph config with one named route and no configured components.
    pub fn new(route_id: ModelId, route: RouteConfig) -> Self {
        Self {
            components: ComponentCatalog::default(),
            backends: BTreeMap::new(),
            routes: BTreeMap::from([(route_id, route)]),
        }
    }

    /// Returns whether this graph contributes no component, backend, or route definitions.
    pub fn is_empty(&self) -> bool {
        self.components.endpoints.is_empty()
            && self.components.targets.is_empty()
            && self.components.request_processors.is_empty()
            && self.components.response_processors.is_empty()
            && self.backends.is_empty()
            && self.routes.is_empty()
    }

    /// Merges another graph into this one while rejecting ambiguous IDs.
    pub fn merge(&mut self, other: GraphConfig) -> Result<()> {
        merge_map(
            "endpoint",
            &mut self.components.endpoints,
            other.components.endpoints,
        )?;
        merge_map(
            "target",
            &mut self.components.targets,
            other.components.targets,
        )?;
        merge_map(
            "request processor",
            &mut self.components.request_processors,
            other.components.request_processors,
        )?;
        merge_map(
            "response processor",
            &mut self.components.response_processors,
            other.components.response_processors,
        )?;
        merge_map("backend", &mut self.backends, other.backends)?;
        merge_map("route", &mut self.routes, other.routes)?;
        Ok(())
    }

    /// Adds an endpoint definition to this graph.
    pub fn endpoint(&mut self, id: EndpointId, endpoint: EndpointConfig) -> Result<&mut Self> {
        insert_unique("endpoint", &mut self.components.endpoints, id, endpoint).map(|()| self)
    }

    /// Adds a target definition to this graph.
    pub fn target(&mut self, id: LlmTargetId, target: TargetConfig) -> Result<&mut Self> {
        insert_unique("target", &mut self.components.targets, id, target).map(|()| self)
    }

    /// Adds a request processor definition to this graph.
    pub fn request_processor(
        &mut self,
        id: ComponentId,
        processor: RequestProcessorConfig,
    ) -> Result<&mut Self> {
        insert_unique(
            "request processor",
            &mut self.components.request_processors,
            id,
            processor,
        )
        .map(|()| self)
    }

    /// Adds a response processor definition to this graph.
    pub fn response_processor(
        &mut self,
        id: ComponentId,
        processor: ResponseProcessorConfig,
    ) -> Result<&mut Self> {
        insert_unique(
            "response processor",
            &mut self.components.response_processors,
            id,
            processor,
        )
        .map(|()| self)
    }

    /// Adds a backend definition to this graph.
    pub fn backend(&mut self, id: BackendId, backend: BackendConfig) -> Result<&mut Self> {
        insert_unique("backend", &mut self.backends, id, backend).map(|()| self)
    }

    /// Adds an explicit route definition to this graph.
    pub fn route(&mut self, id: ModelId, route: RouteConfig) -> Result<&mut Self> {
        insert_unique("route", &mut self.routes, id, route).map(|()| self)
    }

    /// Adds the default public entry for a normal single-route profile.
    pub fn profile_entry(
        &mut self,
        profile_id: &ProfileId,
        backend: BackendId,
        request_pipeline: impl IntoIterator<Item = ComponentId>,
        response_pipeline: impl IntoIterator<Item = ComponentId>,
        display_name: impl Into<String>,
    ) -> Result<&mut Self> {
        let route_id = ModelId::new(profile_id.as_str().to_string())?;
        self.route(
            route_id,
            RouteConfig::with_display_name(
                backend,
                request_pipeline,
                response_pipeline,
                display_name,
            ),
        )?;
        Ok(self)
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
        let runtime = BuiltComponents::build(&self.components, &self.backends, resources)?;
        let mut table = SwitchyardTable::with_resources(resources.clone())
            .with_stats_enabled(backend_stats || response_stats);
        for (route_id, route) in &self.routes {
            let profile = runtime.build_route(route)?;
            let display_name = route.display_name.as_deref().unwrap_or(route_id.as_str());
            table.insert_shared_with_display_name(
                route_id.clone(),
                display_name.to_string(),
                profile,
            )?;
        }
        // Direct target routes are explicit opt-ins because they bypass route
        // processors such as random routing and classifier routing.
        for (target_id, target_config) in &self.components.targets {
            if !target_config.expose {
                continue;
            }
            let target = runtime.target(target_id)?;
            let profile = runtime.build_direct_target_route(
                target_id,
                request_stats,
                backend_stats,
                response_stats,
            )?;
            for route in implicit_target_routes(target_id, &target.model)? {
                table.insert_shared_with_display_name(
                    route.model_id,
                    route.display_name,
                    profile.clone(),
                )?;
            }
        }
        Ok(table)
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
            route.validate_with_owner(&self.components, &format!("route {route_id}"))?;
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
            .flat_map(|route| route.request_pipeline.iter())
            .collect()
    }

    /// Returns every response processor referenced by a configured route.
    fn referenced_response_processors(&self) -> BTreeSet<&ComponentId> {
        self.routes
            .values()
            .flat_map(|route| route.response_pipeline.iter())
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
        let backend = self.backend_config(&route.backend)?;
        let accepted_targets =
            backend.accepted_targets(&route.backend, &self.components, &self.backends)?;

        for processor_id in &route.request_pipeline {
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
                if let Some(existing) = owners.insert(route.model_id.clone(), owner) {
                    return Err(SwitchyardError::InvalidConfig(format!(
                        "target {target_id} public {} {} conflicts with {existing}",
                        route.public_kind, route.model_id,
                    )));
                }
            }
        }
        Ok(())
    }

    /// Looks up one backend config by ID.
    fn backend_config(&self, id: &BackendId) -> Result<&BackendConfig> {
        self.backends.get(id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("backend {id} is not configured"))
        })
    }
}

// Inserts one keyed config value and turns duplicate keys into typed config errors.
fn insert_unique<K, V>(kind: &'static str, map: &mut BTreeMap<K, V>, id: K, value: V) -> Result<()>
where
    K: Clone + Display + Ord,
{
    if map.contains_key(&id) {
        return Err(SwitchyardError::DuplicateRegistration {
            kind,
            id: id.to_string(),
        });
    }
    map.insert(id, value);
    Ok(())
}

// Merges one keyed config map and applies the same duplicate-ID rule.
fn merge_map<K, V>(
    kind: &'static str,
    destination: &mut BTreeMap<K, V>,
    source: BTreeMap<K, V>,
) -> Result<()>
where
    K: Clone + Display + Ord,
{
    for (id, value) in source {
        insert_unique(kind, destination, id, value)?;
    }
    Ok(())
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

/// Flat runtime handles built once from serde-facing component config.
struct BuiltComponents {
    targets: BTreeMap<LlmTargetId, LlmTarget>,
    request_processors: BTreeMap<ComponentId, Arc<dyn RequestProcessor>>,
    response_processors: BTreeMap<ComponentId, Arc<dyn ResponseProcessor>>,
    backends: BTreeMap<BackendId, Arc<dyn LlmBackend>>,
    resources: BuildResources,
}

impl BuiltComponents {
    /// Builds shared runtime objects without changing the public config shape.
    fn build(
        components: &ComponentCatalog,
        backends: &BTreeMap<BackendId, BackendConfig>,
        resources: &BuildResources,
    ) -> Result<Self> {
        let targets = components.resolved_targets()?;
        let request_processors = components.build_request_processors(&targets)?;
        let response_processors = components.build_response_processors(resources)?;
        let backend_cache = BackendBuildCache::default();
        let mut built_backends = BTreeMap::new();
        for backend_id in backends.keys() {
            let backend = backend_cache
                .build_backend(backend_id, components, backends, &targets, resources)?;
            built_backends.insert(backend_id.clone(), backend);
        }

        Ok(Self {
            targets,
            request_processors,
            response_processors,
            backends: built_backends,
            resources: resources.clone(),
        })
    }

    /// Looks up one resolved target.
    fn target(&self, target_id: &LlmTargetId) -> Result<&LlmTarget> {
        self.targets.get(target_id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("target {target_id} is not configured"))
        })
    }

    /// Builds a route chain from shared processors and a shared backend.
    fn build_route(&self, route: &RouteConfig) -> Result<Arc<Profile>> {
        let request_pipeline = self.request_pipeline(&route.request_pipeline)?;
        let response_pipeline = self.response_pipeline(&route.response_pipeline)?;
        let backend = self.backends.get(&route.backend).cloned().ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("backend {} is not configured", route.backend))
        })?;

        Ok(Arc::new(
            Profile::builder()
                .request_pipeline(request_pipeline)
                .backend(backend)
                .response_pipeline(response_pipeline)
                .build(),
        ))
    }

    /// Builds the minimal direct target path used by `target.expose = true`.
    fn build_direct_target_route(
        &self,
        target_id: &LlmTargetId,
        request_stats: bool,
        backend_stats: bool,
        response_stats: bool,
    ) -> Result<Arc<Profile>> {
        let target = self.target(target_id)?;
        let mut backend = build_native_backend_for_target(target)?;
        // Preserve shared stats semantics for direct target calls without
        // running router-specific request processors.
        if backend_stats {
            backend = Arc::new(StatsLlmBackend::new(
                backend,
                self.resources.stats_accumulator().clone(),
            ));
        }

        let mut request_processors: Vec<Arc<dyn RequestProcessor>> = Vec::new();
        if request_stats {
            request_processors.push(Arc::new(StatsRequestProcessor));
        }

        let mut response_processors: Vec<Arc<dyn ResponseProcessor>> = Vec::new();
        if response_stats {
            response_processors.push(Arc::new(StatsResponseProcessor::new(
                self.resources.stats_accumulator().clone(),
            )));
        }

        Ok(Arc::new(Profile::new(
            request_processors,
            backend,
            response_processors,
        )))
    }

    /// Converts ordered request processor IDs into a runtime pipeline.
    fn request_pipeline(&self, ids: &[ComponentId]) -> Result<RequestPipeline> {
        ids.iter()
            .map(|id| {
                self.request_processors.get(id).cloned().ok_or_else(|| {
                    SwitchyardError::InvalidConfig(format!(
                        "request processor {id} is not configured"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()
            .map(RequestPipeline::new)
    }

    /// Converts ordered response processor IDs into a runtime pipeline.
    fn response_pipeline(&self, ids: &[ComponentId]) -> Result<ResponsePipeline> {
        ids.iter()
            .map(|id| {
                self.response_processors.get(id).cloned().ok_or_else(|| {
                    SwitchyardError::InvalidConfig(format!(
                        "response processor {id} is not configured"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()
            .map(ResponsePipeline::new)
    }
}
