// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request processor adapter for the random-routing recipe.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use switchyard_core::{
    ChatRequest, LlmTarget, LlmTargetId, ProxyContext, RequestProcessor, Result, SwitchyardError,
};

use super::config::RequestProcessorConfigSpec;
use crate::config::ComponentCatalog;
use crate::recipes::{RandomRoutingDecision, RandomRoutingEngine, RandomRoutingProcessorConfig};

const DEFAULT_STRONG_PROBABILITY: f64 = 0.5;

/// Declarative config for the random-routing request processor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RandomRoutingRequestProcessorConfig {
    pub strong_target: LlmTargetId,
    pub weak_target: LlmTargetId,
    #[serde(default = "default_strong_probability")]
    pub strong_probability: f64,
    #[serde(default)]
    pub rng_seed: Option<u64>,
}

impl RandomRoutingRequestProcessorConfig {
    /// Creates a config that routes between two named targets with a 50/50 split.
    pub fn new(strong_target: LlmTargetId, weak_target: LlmTargetId) -> Self {
        Self {
            strong_target,
            weak_target,
            strong_probability: DEFAULT_STRONG_PROBABILITY,
            rng_seed: None,
        }
    }

    /// Converts named target references into the runtime random-routing config.
    pub fn to_runtime_config(
        &self,
        targets: &BTreeMap<LlmTargetId, LlmTarget>,
    ) -> Result<RandomRoutingProcessorConfig> {
        self.to_runtime_config_with(|target_id, field| {
            targets.get(target_id).cloned().ok_or_else(|| {
                SwitchyardError::InvalidConfig(format!(
                    "{field} references unknown target {target_id}"
                ))
            })
        })
    }

    fn to_runtime_config_with<F>(
        &self,
        mut resolve_target: F,
    ) -> Result<RandomRoutingProcessorConfig>
    where
        F: FnMut(&LlmTargetId, &'static str) -> Result<LlmTarget>,
    {
        self.runtime_config_from_targets(
            resolve_target(&self.strong_target, "strong_target")?,
            resolve_target(&self.weak_target, "weak_target")?,
        )
    }
}

impl RequestProcessorConfigSpec for RandomRoutingRequestProcessorConfig {
    fn validate(&self, components: &ComponentCatalog) -> Result<()> {
        self.to_runtime_config_from_catalog(components).map(|_| ())
    }

    fn selected_targets(&self) -> Vec<&LlmTargetId> {
        vec![&self.strong_target, &self.weak_target]
    }

    fn build(&self, components: &ComponentCatalog) -> Result<Arc<dyn RequestProcessor>> {
        let runtime_config = self.to_runtime_config_from_catalog(components)?;
        Ok(Arc::new(RandomRoutingRequestProcessor::new(
            runtime_config,
        )?))
    }
}

impl RandomRoutingRequestProcessorConfig {
    fn to_runtime_config_from_catalog(
        &self,
        components: &ComponentCatalog,
    ) -> Result<RandomRoutingProcessorConfig> {
        self.to_runtime_config_with(|target_id, field| {
            target_from_catalog(components, target_id, field).cloned()
        })
    }

    fn runtime_config_from_targets(
        &self,
        strong: LlmTarget,
        weak: LlmTarget,
    ) -> Result<RandomRoutingProcessorConfig> {
        Ok(RandomRoutingProcessorConfig::new(strong, weak)
            .with_strong_probability(self.strong_probability)?
            .with_rng_seed(self.rng_seed))
    }
}

/// Request processor that rewrites the request model using a random-routing engine.
pub struct RandomRoutingRequestProcessor {
    engine: RandomRoutingEngine,
}

impl fmt::Debug for RandomRoutingRequestProcessor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RandomRoutingRequestProcessor")
            .field("engine", &self.engine)
            .finish()
    }
}

impl RandomRoutingRequestProcessor {
    /// Creates a processor from random-routing config.
    pub fn new(config: RandomRoutingProcessorConfig) -> Result<Self> {
        Ok(Self {
            engine: RandomRoutingEngine::new(config)?,
        })
    }

    /// Returns the immutable routing configuration.
    pub fn config(&self) -> &RandomRoutingProcessorConfig {
        self.engine.config()
    }

    /// Selects a target without mutating a request.
    pub fn select(&self, original_model: Option<String>) -> Result<RandomRoutingDecision> {
        self.engine.select(original_model)
    }
}

#[async_trait]
impl RequestProcessor for RandomRoutingRequestProcessor {
    async fn process(
        &self,
        ctx: &mut ProxyContext,
        mut request: ChatRequest,
    ) -> Result<ChatRequest> {
        let decision = self.select(request.model().map(str::to_owned))?;
        request.set_model(decision.selected_model.as_str());
        ctx.selected_model = Some(decision.selected_model.clone());
        ctx.selected_target = Some(decision.selected_target.clone());
        ctx.insert(decision);
        Ok(request)
    }
}

fn default_strong_probability() -> f64 {
    DEFAULT_STRONG_PROBABILITY
}

fn target_from_catalog<'a>(
    components: &'a ComponentCatalog,
    target_id: &LlmTargetId,
    field: &str,
) -> Result<&'a LlmTarget> {
    components.target(target_id).map_err(|error| {
        SwitchyardError::InvalidConfig(format!(
            "{field} references invalid target {target_id}: {error}"
        ))
    })
}
