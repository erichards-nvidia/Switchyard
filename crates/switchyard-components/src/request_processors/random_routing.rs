// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request processor and runtime support for random routing.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use switchyard_core::{
    ChatRequest, LlmTarget, LlmTargetId, ModelId, ProxyContext, RequestProcessor, Result,
    SwitchyardError,
};

use super::config::RequestProcessorConfigSpec;
use crate::config::ComponentCatalog;

const DEFAULT_STRONG_PROBABILITY: f64 = 0.5;

/// Named side of a strong/weak random-routing decision.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RandomRoutingTier {
    Strong,
    Weak,
}

impl RandomRoutingTier {
    /// Returns the stable lowercase tier label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Strong => "strong",
            Self::Weak => "weak",
        }
    }
}

/// Runtime config for weighted random routing between two LLM targets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RandomRoutingProcessorConfig {
    pub strong: LlmTarget,
    pub weak: LlmTarget,
    pub strong_probability: f64,
    pub rng_seed: Option<u64>,
}

impl RandomRoutingProcessorConfig {
    /// Creates a config with a 50/50 split and entropy-backed randomness.
    pub fn new(strong: LlmTarget, weak: LlmTarget) -> Self {
        Self {
            strong,
            weak,
            strong_probability: DEFAULT_STRONG_PROBABILITY,
            rng_seed: None,
        }
    }

    /// Creates a config from just strong and weak model names.
    pub fn from_models(
        strong_model: impl Into<String>,
        weak_model: impl Into<String>,
    ) -> Result<Self> {
        Ok(Self::new(
            LlmTarget::new(
                LlmTargetId::from_static("strong"),
                ModelId::new(strong_model)?,
            ),
            LlmTarget::new(LlmTargetId::from_static("weak"), ModelId::new(weak_model)?),
        ))
    }

    /// Sets the probability of selecting the strong tier.
    pub fn with_strong_probability(mut self, strong_probability: f64) -> Result<Self> {
        validate_probability(strong_probability)?;
        self.strong_probability = strong_probability;
        Ok(self)
    }

    /// Sets an optional seed for deterministic routing sequences.
    pub fn with_rng_seed(mut self, rng_seed: impl Into<Option<u64>>) -> Self {
        self.rng_seed = rng_seed.into();
        self
    }

    /// Validates the random-routing configuration.
    pub fn validate(&self) -> Result<()> {
        validate_probability(self.strong_probability)
    }
}

/// Captures the chosen strong/weak side and target for downstream components.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RandomRoutingDecision {
    pub tier: RandomRoutingTier,
    pub selected_target: LlmTargetId,
    pub selected_model: ModelId,
    pub original_model: Option<String>,
    pub strong_probability: f64,
    pub draw: f64,
}

/// Pure random-routing engine decoupled from request mutation.
pub struct RandomRoutingEngine {
    config: RandomRoutingProcessorConfig,
    rng: Mutex<StdRng>,
}

impl fmt::Debug for RandomRoutingEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RandomRoutingEngine")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl RandomRoutingEngine {
    /// Creates a routing engine and initializes its random number generator.
    pub fn new(config: RandomRoutingProcessorConfig) -> Result<Self> {
        config.validate()?;
        let rng = match config.rng_seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };
        Ok(Self {
            config,
            rng: Mutex::new(rng),
        })
    }

    /// Returns the immutable routing configuration.
    pub fn config(&self) -> &RandomRoutingProcessorConfig {
        &self.config
    }

    /// Selects a target without mutating a request.
    pub fn select(&self, original_model: Option<String>) -> Result<RandomRoutingDecision> {
        let draw = self.next_draw()?;
        let tier = if draw < self.config.strong_probability {
            RandomRoutingTier::Strong
        } else {
            RandomRoutingTier::Weak
        };
        let selected = self.tier_config(tier);
        Ok(RandomRoutingDecision {
            tier,
            selected_target: selected.id.clone(),
            selected_model: selected.model.clone(),
            original_model,
            strong_probability: self.config.strong_probability,
            draw,
        })
    }

    // Returns the configured target for the selected tier.
    fn tier_config(&self, tier: RandomRoutingTier) -> &LlmTarget {
        match tier {
            RandomRoutingTier::Strong => &self.config.strong,
            RandomRoutingTier::Weak => &self.config.weak,
        }
    }

    // Draws the next probability sample while surfacing poisoned-lock failures.
    fn next_draw(&self) -> Result<f64> {
        let mut rng = self
            .rng
            .lock()
            .map_err(|_| SwitchyardError::Other("random routing rng mutex poisoned".to_string()))?;
        Ok(rng.gen())
    }
}

/// Declarative config for the random-routing request processor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RandomRoutingRequestProcessorConfig {
    /// Target selected when the random draw falls under `strong_probability`.
    pub strong_target: LlmTargetId,
    /// Target selected when the random draw falls outside `strong_probability`.
    pub weak_target: LlmTargetId,
    /// Probability of selecting `strong_target`.
    #[serde(default = "default_strong_probability")]
    pub strong_probability: f64,
    /// Optional deterministic RNG seed for reproducible routing tests.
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

    fn build(
        &self,
        _components: &ComponentCatalog,
        resolved_targets: &BTreeMap<LlmTargetId, LlmTarget>,
    ) -> Result<Arc<dyn RequestProcessor>> {
        let runtime_config = self.to_runtime_config(resolved_targets)?;
        Ok(Arc::new(RandomRoutingRequestProcessor::new(
            runtime_config,
        )?))
    }
}

impl RandomRoutingRequestProcessorConfig {
    /// Resolves target references from the shared component catalog.
    fn to_runtime_config_from_catalog(
        &self,
        components: &ComponentCatalog,
    ) -> Result<RandomRoutingProcessorConfig> {
        self.to_runtime_config_with(|target_id, field| {
            target_from_catalog(components, target_id, field)
        })
    }

    /// Builds the runtime random-routing config from resolved targets.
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
    // Rewrites the model field and stamps typed routing metadata into context.
    async fn process(
        &self,
        ctx: &mut ProxyContext,
        mut request: ChatRequest,
    ) -> Result<ChatRequest> {
        let decision = self.select(request.model().map(str::to_owned))?;
        request.set_model(decision.selected_model.as_str());
        ctx.set_selected_target(decision.selected_target.clone());
        ctx.insert(decision);
        Ok(request)
    }
}

// Serde default for omitted `strong_probability`.
fn default_strong_probability() -> f64 {
    DEFAULT_STRONG_PROBABILITY
}

// Resolves one target and wraps errors with the config field that referenced it.
fn target_from_catalog(
    components: &ComponentCatalog,
    target_id: &LlmTargetId,
    field: &str,
) -> Result<LlmTarget> {
    components.resolved_target(target_id).map_err(|error| {
        SwitchyardError::InvalidConfig(format!(
            "{field} references invalid target {target_id}: {error}"
        ))
    })
}

// Validates the weighted random-routing probability.
fn validate_probability(strong_probability: f64) -> Result<()> {
    if strong_probability.is_finite() && (0.0..=1.0).contains(&strong_probability) {
        return Ok(());
    }
    Err(SwitchyardError::InvalidConfig(format!(
        "strong_probability must be finite and in [0.0, 1.0], got {strong_probability:?}"
    )))
}
