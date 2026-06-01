// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! User-facing profile config root.
//!
//! Normal users configure endpoints, targets, and profiles. Profiles compile
//! into `GraphConfig`, the lower-level route graph used to validate and build
//! the runtime `SwitchyardTable`.

use std::collections::BTreeMap;
use std::env;
use std::path::Path;

use serde::{Deserialize, Serialize};
use switchyard_core::{
    EndpointConfig, EndpointId, LlmTargetId, ProfileId, Result, SwitchyardError,
};

use super::catalog::ComponentCatalog;
use super::graph::GraphConfig;
use super::loader::{
    load_switchyard_config, parse_switchyard_config, parse_switchyard_config_with_env, ConfigFormat,
};
use super::resources::BuildResources;
use super::table::SwitchyardTable;
use super::target::TargetConfig;
use crate::profiles::{ProfileConfig, ProfileContext};

/// Top-level user-facing config for building a `SwitchyardTable`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchyardConfig {
    /// Shared endpoint definitions referenced by target configs.
    #[serde(
        default,
        rename = "endpoints",
        alias = "endpoint",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub endpoints: BTreeMap<EndpointId, EndpointConfig>,
    /// Shared target definitions referenced by profiles.
    #[serde(
        default,
        rename = "targets",
        alias = "target",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub targets: BTreeMap<LlmTargetId, TargetConfig>,
    /// Named profiles that become public route entries.
    #[serde(
        default,
        rename = "profiles",
        alias = "profile",
        alias = "routing-profiles",
        alias = "routing_profiles"
    )]
    pub profiles: BTreeMap<ProfileId, ProfileConfig>,
}

impl SwitchyardConfig {
    /// Creates a config from shared targets and profile definitions.
    pub fn new(
        targets: BTreeMap<LlmTargetId, TargetConfig>,
        profiles: BTreeMap<ProfileId, ProfileConfig>,
    ) -> Self {
        Self {
            endpoints: BTreeMap::new(),
            targets,
            profiles,
        }
    }

    /// Reads, interpolates, and decodes a config file.
    pub fn from_path(path: impl AsRef<Path>, format: ConfigFormat) -> Result<Self> {
        load_switchyard_config(path.as_ref(), format)
    }

    /// Parses config text using process environment interpolation.
    pub fn from_str(raw: &str, format: ConfigFormat) -> Result<Self> {
        parse_switchyard_config(raw, format)
    }

    /// Parses config text with caller-provided environment lookup.
    pub fn from_str_with_env_lookup(
        raw: &str,
        format: ConfigFormat,
        env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
    ) -> Result<Self> {
        parse_switchyard_config_with_env(raw, format, env_lookup)
    }

    /// Creates the shared component catalog visible to profile builders.
    pub fn component_catalog(&self) -> ComponentCatalog {
        ComponentCatalog::with_endpoints(
            self.endpoints.clone(),
            self.targets.clone(),
            BTreeMap::new(),
            BTreeMap::new(),
        )
    }

    /// Validates profile references and the generated internal graph.
    pub fn validate(&self) -> Result<()> {
        self.to_graph_config()?.validate()
    }

    /// Compiles all profiles into the detailed graph config.
    pub fn to_graph_config(&self) -> Result<GraphConfig> {
        if self.profiles.is_empty() {
            return Err(SwitchyardError::InvalidConfig(
                "at least one profile must be configured".to_string(),
            ));
        }

        let components = self.component_catalog();
        components.validate()?;

        let mut graph = GraphConfig {
            components: components.clone(),
            ..GraphConfig::empty()
        };

        for (profile_id, profile) in &self.profiles {
            let context = ProfileContext::new(profile_id, &components);
            graph.merge(profile.build_graph(&context)?)?;
        }

        Ok(graph)
    }

    /// Builds a runnable route table with fresh shared resources.
    pub fn build(&self) -> Result<SwitchyardTable> {
        self.build_with_resources(&BuildResources::default())
    }

    /// Builds a runnable route table with caller-owned shared resources.
    pub fn build_with_resources(&self, resources: &BuildResources) -> Result<SwitchyardTable> {
        self.to_graph_config()?.build_with_resources(resources)
    }
}
