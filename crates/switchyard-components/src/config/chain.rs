// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};
use switchyard_core::BackendId;

use super::pipeline::PipelineConfig;

/// Full-chain config that selects the backend used after the request pipeline.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainConfig {
    pub backend: BackendId,
    #[serde(flatten)]
    pub pipeline: PipelineConfig,
}

impl ChainConfig {
    /// Creates a chain with one backend and empty request/response pipelines.
    pub fn new(backend: BackendId) -> Self {
        Self {
            backend,
            pipeline: PipelineConfig::default(),
        }
    }

    /// Creates a chain with one backend and explicit pipeline order.
    pub fn with_pipeline(backend: BackendId, pipeline: PipelineConfig) -> Self {
        Self { backend, pipeline }
    }
}
