// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Factory output bundles for partial middleware and complete chains.

use std::sync::Arc;

use crate::model::ModelEntry;
use crate::pipeline::{RequestPipeline, ResponsePipeline};
use crate::roles::LlmBackend;
use crate::switchyard::Switchyard;

/// Middleware-only factory output that can be composed with a backend elsewhere.
#[derive(Clone, Default)]
pub struct MiddlewareBundle {
    pub request_pipeline: RequestPipeline,
    pub response_pipeline: ResponsePipeline,
    pub model_entries: Vec<ModelEntry>,
}

impl MiddlewareBundle {
    /// Creates an empty bundle with no processors or model entries.
    pub fn empty() -> Self {
        Self::default()
    }
}

/// Complete factory output that includes middleware plus a runnable backend.
#[derive(Clone)]
pub struct FullChainBundle {
    pub middleware: MiddlewareBundle,
    pub backend: Arc<dyn LlmBackend>,
}

impl FullChainBundle {
    /// Converts the bundle into an executable Switchyard chain.
    pub fn into_switchyard(self) -> Switchyard {
        Switchyard::new(
            self.middleware
                .request_pipeline
                .processors()
                .iter()
                .cloned(),
            self.backend,
            self.middleware
                .response_pipeline
                .processors()
                .iter()
                .cloned(),
        )
    }

    /// Returns the models registered by the full chain factory.
    pub fn model_entries(&self) -> &[ModelEntry] {
        &self.middleware.model_entries
    }
}
