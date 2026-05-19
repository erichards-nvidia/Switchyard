// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime lookup table for serving multiple Switchyard routes.
//!
//! Config builds this table once; the server then dispatches requests by the
//! public model/profile ID in each inbound request.

use std::collections::BTreeMap;

use switchyard_core::{
    ChatRequest, ChatResponse, ModelEntry, ModelId, ProxyContext, Result, Switchyard,
    SwitchyardError,
};

use super::resources::BuildResources;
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
    switchyard: Switchyard,
    // Metadata advertised through `/v1/models`.
    model: ModelEntry,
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
        let entry = ModelEntry::route(model_id.clone(), model_id.as_str());
        self.insert_model_entry(entry, switchyard)
    }

    /// Registers one runnable route with caller-provided model metadata.
    pub(crate) fn insert_model_entry(
        &mut self,
        model: ModelEntry,
        switchyard: Switchyard,
    ) -> Result<()> {
        if self.entries.contains_key(&model.model_id) {
            return Err(SwitchyardError::DuplicateRegistration {
                kind: "route",
                id: model.model_id.to_string(),
            });
        }

        self.entries.insert(
            model.model_id.clone(),
            SwitchyardTableEntry { switchyard, model },
        );
        Ok(())
    }

    /// Looks up a route by public model/profile ID.
    pub fn get(&self, model_id: &ModelId) -> Result<&Switchyard> {
        self.entries
            .get(model_id)
            .map(|entry| &entry.switchyard)
            .ok_or_else(|| SwitchyardError::ModelNotFound {
                model: model_id.clone(),
            })
    }

    /// Returns whether a route exists for a model/profile ID.
    pub fn contains(&self, model_id: &ModelId) -> bool {
        self.entries.contains_key(model_id)
    }

    /// Returns advertised model/profile entries.
    pub fn model_entries(&self) -> Vec<&ModelEntry> {
        self.entries.values().map(|entry| &entry.model).collect()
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

    /// Starts every route, rolling back already-started routes if one fails.
    pub async fn startup(&self) -> Result<()> {
        let mut started = Vec::new();
        for (model_id, entry) in &self.entries {
            if let Err(error) = entry.switchyard.startup().await {
                // Roll back only routes that already started, in reverse order,
                // so partially initialized resources are not left running.
                for started_id in started.into_iter().rev() {
                    if let Some(started_entry) = self.entries.get(started_id) {
                        let _ = started_entry.switchyard.shutdown().await;
                    }
                }
                return Err(error);
            }
            started.push(model_id);
        }
        Ok(())
    }

    /// Shuts down every route in reverse deterministic order.
    pub async fn shutdown(&self) -> Result<()> {
        let mut first_error = None;
        for entry in self.entries.values().rev() {
            if let Err(error) = entry.switchyard.shutdown().await {
                // Keep shutting down later routes while preserving the first
                // failure for the caller.
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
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
