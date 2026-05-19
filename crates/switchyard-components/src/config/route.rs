// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config shape for one public Switchyard server route.

use serde::{Deserialize, Serialize};
use switchyard_core::BackendId;

use super::pipeline::PipelineConfig;

/// Public server route config.
///
/// A route is the server-facing unit selected by the request `model` field.
/// It owns one backend and one request/response processor order.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteConfig {
    /// Backend ID used to execute requests for this route.
    pub backend: BackendId,
    /// Request/response processor order for this route.
    #[serde(flatten)]
    pub pipeline: PipelineConfig,
}

impl RouteConfig {
    /// Creates a route with one backend and empty request/response pipelines.
    pub fn new(backend: BackendId) -> Self {
        Self {
            backend,
            pipeline: PipelineConfig::default(),
        }
    }

    /// Creates a route with one backend and explicit pipeline order.
    pub fn with_pipeline(backend: BackendId, pipeline: PipelineConfig) -> Self {
        Self { backend, pipeline }
    }
}
