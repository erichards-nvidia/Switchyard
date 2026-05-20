// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime lookup table for serving multiple Switchyard routes.
//!
//! Config builds this table once; the server then dispatches requests by the
//! public model/profile ID in each inbound request.

use std::collections::BTreeMap;

use std::sync::Arc;

use switchyard_core::{
    ChatRequest, ChatResponse, LlmBackend, ModelId, ProxyContext, RequestProcessor,
    ResponseProcessor, Result, Switchyard, SwitchyardError,
};

use super::resources::BuildResources;
use super::served_model::ServedModel;
use crate::stats::StatsAccumulator;

/// Runnable table of Switchyard routes keyed by public model/profile ID.
#[derive(Clone, Default)]
pub struct SwitchyardTable {
    entries: BTreeMap<ModelId, SwitchyardTableEntry>,
    resources: BuildResources,
    stats_enabled: bool,
}

#[derive(Clone)]
struct SwitchyardTableEntry {
    // Chain used to serve this public model/profile entry.
    switchyard: Arc<Switchyard>,
    // Human label advertised through `/v1/models`.
    display_name: String,
}

impl SwitchyardTable {
    /// Creates an empty route table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty route table that exposes caller-owned shared resources.
    pub fn with_resources(resources: BuildResources) -> Self {
        Self {
            entries: BTreeMap::new(),
            resources,
            stats_enabled: false,
        }
    }

    /// Marks whether this table exposes shared stats resources to the server.
    pub fn with_stats_enabled(mut self, enabled: bool) -> Self {
        self.stats_enabled = enabled;
        self
    }

    /// Registers one runnable route under a public model/profile ID.
    pub fn insert(&mut self, model_id: ModelId, switchyard: Switchyard) -> Result<()> {
        self.insert_shared(model_id, Arc::new(switchyard))
    }

    /// Registers one shared runnable route under a public model/profile ID.
    pub(crate) fn insert_shared(
        &mut self,
        model_id: ModelId,
        switchyard: Arc<Switchyard>,
    ) -> Result<()> {
        let entry = ServedModel::new(model_id.clone(), model_id.as_str());
        self.insert_served_model(entry, switchyard)
    }

    /// Registers one runnable route with caller-provided model metadata.
    pub(crate) fn insert_served_model(
        &mut self,
        model: ServedModel,
        switchyard: Arc<Switchyard>,
    ) -> Result<()> {
        if self.entries.contains_key(&model.id) {
            return Err(SwitchyardError::DuplicateRegistration {
                kind: "route",
                id: model.id.to_string(),
            });
        }

        self.entries.insert(
            model.id,
            SwitchyardTableEntry {
                switchyard,
                display_name: model.display_name,
            },
        );
        Ok(())
    }

    /// Looks up a route by public model/profile ID.
    pub fn get(&self, model_id: &ModelId) -> Result<&Switchyard> {
        self.entries
            .get(model_id)
            .map(|entry| entry.switchyard.as_ref())
            .ok_or_else(|| SwitchyardError::ModelNotFound {
                model: model_id.clone(),
            })
    }

    /// Returns whether a route exists for a model/profile ID.
    pub fn contains(&self, model_id: &ModelId) -> bool {
        self.entries.contains_key(model_id)
    }

    /// Returns advertised model/profile entries.
    pub fn served_models(&self) -> Vec<ServedModel> {
        self.entries
            .iter()
            .map(|(id, entry)| ServedModel::new(id.clone(), entry.display_name.clone()))
            .collect()
    }

    /// Returns the shared resources used to build this table.
    pub fn resources(&self) -> &BuildResources {
        &self.resources
    }

    /// Returns whether shared stats endpoints should be exposed for this table.
    pub fn stats_enabled(&self) -> bool {
        self.stats_enabled
    }

    /// Returns the shared stats accumulator when this table exposes stats routes.
    pub fn stats_accumulator(&self) -> Option<StatsAccumulator> {
        self.stats_enabled
            .then(|| self.resources.stats_accumulator().clone())
    }

    /// Returns the number of routable model/profile IDs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether no routes are configured.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Starts each unique runtime object, rolling back already-started objects on failure.
    pub async fn startup(&self) -> Result<()> {
        self.lifecycle_objects().startup().await
    }

    /// Shuts down each unique runtime object in reverse deterministic order.
    pub async fn shutdown(&self) -> Result<()> {
        self.lifecycle_objects().shutdown().await
    }

    /// Dispatches a request to the route selected by the request's model field.
    pub async fn call(&self, request: ChatRequest) -> Result<ChatResponse> {
        let mut ctx = ProxyContext::default();
        self.call_with_context(&mut ctx, request).await
    }

    /// Dispatches a request with caller-provided context.
    pub async fn call_with_context(
        &self,
        ctx: &mut ProxyContext,
        request: ChatRequest,
    ) -> Result<ChatResponse> {
        let model_id = model_id_for_request(&request)?;
        self.get(&model_id)?.call_with_context(ctx, request).await
    }

    /// Collects unique chain components in deterministic first-seen order.
    fn lifecycle_objects(&self) -> LifecycleObjects {
        let mut objects = LifecycleObjects::default();
        for entry in self.entries.values() {
            let switchyard = &entry.switchyard;
            for processor in switchyard.request_pipeline().processors() {
                objects.push_request_processor(Arc::clone(processor));
            }
            objects.push_backend(Arc::clone(switchyard.backend()));
            for processor in switchyard.response_pipeline().processors() {
                objects.push_response_processor(Arc::clone(processor));
            }
        }
        objects
    }
}

/// Unique lifecycle objects extracted from the serving table.
#[derive(Default)]
struct LifecycleObjects {
    request_processors: Vec<Arc<dyn RequestProcessor>>,
    backends: Vec<Arc<dyn LlmBackend>>,
    response_processors: Vec<Arc<dyn ResponseProcessor>>,
}

impl LifecycleObjects {
    /// Adds a request processor unless this object graph already owns it.
    fn push_request_processor(&mut self, processor: Arc<dyn RequestProcessor>) {
        if !self
            .request_processors
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &processor))
        {
            self.request_processors.push(processor);
        }
    }

    /// Adds a backend unless this object graph already owns it.
    fn push_backend(&mut self, backend: Arc<dyn LlmBackend>) {
        if !self
            .backends
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &backend))
        {
            self.backends.push(backend);
        }
    }

    /// Adds a response processor unless this object graph already owns it.
    fn push_response_processor(&mut self, processor: Arc<dyn ResponseProcessor>) {
        if !self
            .response_processors
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &processor))
        {
            self.response_processors.push(processor);
        }
    }

    /// Starts unique objects in chain order and rolls back on failure.
    async fn startup(&self) -> Result<()> {
        let mut started_requests = Vec::new();
        for processor in &self.request_processors {
            if let Err(error) = processor.startup().await {
                shutdown_request_processors(started_requests).await;
                return Err(error);
            }
            started_requests.push(Arc::clone(processor));
        }

        let mut started_backends = Vec::new();
        for backend in &self.backends {
            if let Err(error) = backend.startup().await {
                shutdown_backends(started_backends).await;
                shutdown_request_processors(started_requests).await;
                return Err(error);
            }
            started_backends.push(Arc::clone(backend));
        }

        let mut started_responses = Vec::new();
        for processor in &self.response_processors {
            if let Err(error) = processor.startup().await {
                shutdown_response_processors(started_responses).await;
                shutdown_backends(started_backends).await;
                shutdown_request_processors(started_requests).await;
                return Err(error);
            }
            started_responses.push(Arc::clone(processor));
        }

        Ok(())
    }

    /// Shuts unique objects down in reverse chain order and preserves first error.
    async fn shutdown(&self) -> Result<()> {
        let mut first_error = None;
        for processor in self.response_processors.iter().rev() {
            if let Err(error) = processor.shutdown().await {
                first_error.get_or_insert(error);
            }
        }
        for backend in self.backends.iter().rev() {
            if let Err(error) = backend.shutdown().await {
                first_error.get_or_insert(error);
            }
        }
        for processor in self.request_processors.iter().rev() {
            if let Err(error) = processor.shutdown().await {
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

/// Best-effort rollback for response processors already started.
async fn shutdown_response_processors(processors: Vec<Arc<dyn ResponseProcessor>>) {
    for processor in processors.into_iter().rev() {
        let _ = processor.shutdown().await;
    }
}

/// Best-effort rollback for backends already started.
async fn shutdown_backends(backends: Vec<Arc<dyn LlmBackend>>) {
    for backend in backends.into_iter().rev() {
        let _ = backend.shutdown().await;
    }
}

/// Best-effort rollback for request processors already started.
async fn shutdown_request_processors(processors: Vec<Arc<dyn RequestProcessor>>) {
    for processor in processors.into_iter().rev() {
        let _ = processor.shutdown().await;
    }
}

/// Extracts the public route key from a request body.
fn model_id_for_request(request: &ChatRequest) -> Result<ModelId> {
    let model = request.model().ok_or_else(|| {
        SwitchyardError::InvalidConfig(
            "request model is required to select a configured route".to_string(),
        )
    })?;
    Ok(ModelId::new(model.to_string())?)
}
