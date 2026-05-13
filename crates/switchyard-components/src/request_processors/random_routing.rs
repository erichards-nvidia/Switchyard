// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request processor adapter for the random-routing recipe.

use std::fmt;

use async_trait::async_trait;
use switchyard_core::{ChatRequest, ProxyContext, RequestProcessor, Result};

use crate::recipes::{RandomRoutingDecision, RandomRoutingEngine, RandomRoutingProcessorConfig};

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
