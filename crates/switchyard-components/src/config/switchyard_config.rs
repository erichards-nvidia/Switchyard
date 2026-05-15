// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use switchyard_core::{
    BackendId, ComponentId, LlmTargetId, ModelId, Result, Switchyard, SwitchyardError,
};

use super::catalog::ComponentCatalog;
use super::chain::ChainConfig;
use super::resources::BuildResources;
use super::table::SwitchyardTable;
use super::validation::reject_unused_components_in_set;
use crate::backends::BackendConfig;

/// Complete typed config for a server-visible set of named Switchyard chains.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchyardConfig {
    #[serde(flatten)]
    pub components: ComponentCatalog,
    #[serde(default)]
    pub backends: BTreeMap<BackendId, BackendConfig>,
    #[serde(rename = "chain")]
    pub chains: BTreeMap<ModelId, ChainConfig>,
}

impl SwitchyardConfig {
    /// Creates a server config with one named chain and no configured components.
    pub fn new(chain_id: ModelId, chain: ChainConfig) -> Self {
        Self {
            components: ComponentCatalog::default(),
            backends: BTreeMap::new(),
            chains: BTreeMap::from([(chain_id, chain)]),
        }
    }

    /// Validates component references and config-local invariants.
    pub fn validate(&self) -> Result<()> {
        self.components.validate()?;
        self.validate_chains()?;
        self.validate_backends()
    }

    /// Builds a runnable named chain table with fresh shared resources.
    pub fn build(&self) -> Result<SwitchyardTable> {
        self.build_with_resources(&BuildResources::default())
    }

    /// Builds a runnable named chain table with caller-owned shared resources.
    pub fn build_with_resources(&self, resources: &BuildResources) -> Result<SwitchyardTable> {
        self.validate()?;

        let mut table = SwitchyardTable::with_resources(resources.clone());
        for (chain_id, chain) in &self.chains {
            let switchyard = self.build_chain(chain, resources)?;
            table.insert(chain_id.clone(), chain.backend.clone(), switchyard)?;
        }
        Ok(table)
    }

    /// Builds one configured chain by ID with caller-owned shared resources.
    pub fn build_chain_with_resources(
        &self,
        chain_id: &ModelId,
        resources: &BuildResources,
    ) -> Result<Switchyard> {
        self.validate()?;
        let chain = self.chain(chain_id)?;
        self.build_chain(chain, resources)
    }

    fn build_chain(&self, chain: &ChainConfig, resources: &BuildResources) -> Result<Switchyard> {
        let middleware =
            self.components
                .build_middleware(&chain.pipeline, resources, "chain pipeline")?;
        let backend = self.backend(&chain.backend)?.build(
            &chain.backend,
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

    fn validate_chains(&self) -> Result<()> {
        if self.chains.is_empty() {
            return Err(SwitchyardError::InvalidConfig(
                "at least one chain must be configured".to_string(),
            ));
        }

        for (chain_id, chain) in &self.chains {
            if !self.backends.contains_key(&chain.backend) {
                return Err(SwitchyardError::InvalidConfig(format!(
                    "chain {chain_id} references unknown backend {}",
                    chain.backend
                )));
            }
            chain
                .pipeline
                .validate_with_owner(&self.components, &format!("chain {chain_id}"))?;
            self.validate_chain_target_selection(chain_id, chain)?;
        }

        let request_refs = self.referenced_request_processors();
        reject_unused_components_in_set(
            "request processor",
            &self.components.request_processors,
            &request_refs,
            "chains",
        )?;

        let response_refs = self.referenced_response_processors();
        reject_unused_components_in_set(
            "response processor",
            &self.components.response_processors,
            &response_refs,
            "chains",
        )?;

        let backend_refs = self.referenced_backends();
        reject_unused_components_in_set("backend", &self.backends, &backend_refs, "chains")
    }

    fn referenced_request_processors(&self) -> BTreeSet<&ComponentId> {
        self.chains
            .values()
            .flat_map(|chain| chain.pipeline.request_pipeline.iter())
            .collect()
    }

    fn referenced_response_processors(&self) -> BTreeSet<&ComponentId> {
        self.chains
            .values()
            .flat_map(|chain| chain.pipeline.response_pipeline.iter())
            .collect()
    }

    fn referenced_backends(&self) -> BTreeSet<&BackendId> {
        let mut refs = BTreeSet::new();
        for chain in self.chains.values() {
            self.collect_backend_refs(&chain.backend, &mut refs);
        }
        refs
    }

    fn validate_chain_target_selection(
        &self,
        chain_id: &ModelId,
        chain: &ChainConfig,
    ) -> Result<()> {
        let backend = self.backend(&chain.backend)?;
        let accepted_targets =
            backend.accepted_targets(&chain.backend, &self.components, &self.backends)?;

        for processor_id in &chain.pipeline.request_pipeline {
            let processor = self
                .components
                .request_processors
                .get(processor_id)
                .ok_or_else(|| {
                    SwitchyardError::InvalidConfig(format!(
                        "chain {chain_id} references unknown request processor {processor_id}"
                    ))
                })?;

            for selected_target in processor.selected_targets() {
                if !accepted_targets.contains(selected_target) {
                    return Err(SwitchyardError::InvalidConfig(format!(
                        "chain {chain_id} request processor {processor_id} can select target {selected_target}, but backend {} accepts: {}",
                        chain.backend,
                        format_target_set(&accepted_targets),
                    )));
                }
            }
        }
        Ok(())
    }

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

    fn chain(&self, id: &ModelId) -> Result<&ChainConfig> {
        self.chains
            .get(id)
            .ok_or_else(|| SwitchyardError::ModelNotFound { model: id.clone() })
    }

    fn validate_backends(&self) -> Result<()> {
        for (backend_id, config) in &self.backends {
            config.validate(backend_id, &self.components, &self.backends)?;
        }
        Ok(())
    }

    fn backend(&self, id: &BackendId) -> Result<&BackendConfig> {
        self.backends.get(id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("backend {id} is not configured"))
        })
    }
}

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
