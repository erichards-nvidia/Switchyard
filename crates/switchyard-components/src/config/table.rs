// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use switchyard_core::{
    BackendId, ChatRequest, ChatResponse, ModelEntry, ModelId, ProxyContext, Result, Switchyard,
    SwitchyardError,
};

use super::resources::BuildResources;

/// Runnable table of Switchyard chains keyed by public model/profile ID.
#[derive(Clone, Default)]
pub struct SwitchyardTable {
    chains: BTreeMap<ModelId, Switchyard>,
    model_entries: Vec<ModelEntry>,
    resources: BuildResources,
}

impl SwitchyardTable {
    /// Creates an empty chain table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty chain table that exposes caller-owned shared resources.
    pub fn with_resources(resources: BuildResources) -> Self {
        Self {
            chains: BTreeMap::new(),
            model_entries: Vec::new(),
            resources,
        }
    }

    /// Registers one runnable chain under a public model/profile ID.
    pub fn insert(
        &mut self,
        model_id: ModelId,
        backend_id: BackendId,
        chain: Switchyard,
    ) -> Result<()> {
        if self.chains.contains_key(&model_id) {
            return Err(SwitchyardError::DuplicateRegistration {
                kind: "chain",
                id: model_id.to_string(),
            });
        }

        self.model_entries.push(ModelEntry::configured_chain(
            model_id.clone(),
            model_id.as_str(),
            backend_id,
        ));
        self.chains.insert(model_id, chain);
        Ok(())
    }

    /// Looks up a chain by public model/profile ID.
    pub fn get(&self, model_id: &ModelId) -> Result<&Switchyard> {
        self.chains
            .get(model_id)
            .ok_or_else(|| SwitchyardError::ModelNotFound {
                model: model_id.clone(),
            })
    }

    /// Returns whether a chain exists for a model/profile ID.
    pub fn contains(&self, model_id: &ModelId) -> bool {
        self.chains.contains_key(model_id)
    }

    /// Returns configured chains in deterministic key order.
    pub fn chains(&self) -> &BTreeMap<ModelId, Switchyard> {
        &self.chains
    }

    /// Returns advertised model/profile entries.
    pub fn model_entries(&self) -> &[ModelEntry] {
        &self.model_entries
    }

    /// Returns the shared resources used to build this table.
    pub fn resources(&self) -> &BuildResources {
        &self.resources
    }

    /// Returns the number of configured chains.
    pub fn len(&self) -> usize {
        self.chains.len()
    }

    /// Returns whether no chains are configured.
    pub fn is_empty(&self) -> bool {
        self.chains.is_empty()
    }

    /// Starts every chain, rolling back already-started chains if one fails.
    pub async fn startup(&self) -> Result<()> {
        let mut started = Vec::new();
        for (model_id, chain) in &self.chains {
            if let Err(error) = chain.startup().await {
                for started_id in started.into_iter().rev() {
                    if let Some(started_chain) = self.chains.get(started_id) {
                        let _ = started_chain.shutdown().await;
                    }
                }
                return Err(error);
            }
            started.push(model_id);
        }
        Ok(())
    }

    /// Shuts down every chain in reverse deterministic order.
    pub async fn shutdown(&self) -> Result<()> {
        let mut first_error = None;
        for chain in self.chains.values().rev() {
            if let Err(error) = chain.shutdown().await {
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Dispatches a request to the chain selected by the request's model field.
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

fn model_id_for_request(request: &ChatRequest) -> Result<ModelId> {
    let model = request.model().ok_or_else(|| {
        SwitchyardError::InvalidConfig(
            "request model is required to select a configured chain".to_string(),
        )
    })?;
    Ok(ModelId::new(model.to_string())?)
}
