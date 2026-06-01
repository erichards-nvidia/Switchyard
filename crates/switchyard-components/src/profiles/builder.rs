// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Internal helpers used by profile macros to lower pipelines into graph config.

use switchyard_core::{BackendId, ComponentId, ProfileId, Result};

use crate::backends::BackendConfig;
use crate::config::GraphConfig;
use crate::request_processors::RequestProcessorConfig;
use crate::response_processors::ResponseProcessorConfig;

/// Macro support type for compiling a profile-local pipeline into a graph.
///
/// This is public only through the crate's hidden macro support module so
/// exported macros can expand in integration tests and downstream crates. It is
/// not a stable user-facing API.
#[doc(hidden)]
pub struct ProfilePipelineBuilder<'a> {
    profile_id: &'a ProfileId,
    graph: GraphConfig,
    request_pipeline: Vec<ComponentId>,
    response_pipeline: Vec<ComponentId>,
}

impl<'a> ProfilePipelineBuilder<'a> {
    /// Creates an empty profile-scoped pipeline builder.
    pub fn new(profile_id: &'a ProfileId) -> Self {
        Self {
            profile_id,
            graph: GraphConfig::empty(),
            request_pipeline: Vec::new(),
            response_pipeline: Vec::new(),
        }
    }

    /// Adds a request processor and appends it to the route request pipeline.
    pub fn request(
        &mut self,
        suffix: impl AsRef<str>,
        processor: impl Into<RequestProcessorConfig>,
    ) -> Result<ComponentId> {
        let id = self.component_id(suffix.as_ref())?;
        self.graph.request_processor(id.clone(), processor.into())?;
        self.request_pipeline.push(id.clone());
        Ok(id)
    }

    /// Conditionally adds a request processor to the route request pipeline.
    pub fn request_if(
        &mut self,
        enabled: bool,
        suffix: impl AsRef<str>,
        processor: impl Into<RequestProcessorConfig>,
    ) -> Result<Option<ComponentId>> {
        if enabled {
            return self.request(suffix, processor).map(Some);
        }
        Ok(None)
    }

    /// Adds a response processor and appends it to the route response pipeline.
    pub fn response(
        &mut self,
        suffix: impl AsRef<str>,
        processor: impl Into<ResponseProcessorConfig>,
    ) -> Result<ComponentId> {
        let id = self.component_id(suffix.as_ref())?;
        self.graph
            .response_processor(id.clone(), processor.into())?;
        self.response_pipeline.push(id.clone());
        Ok(id)
    }

    /// Conditionally adds a response processor to the route response pipeline.
    pub fn response_if(
        &mut self,
        enabled: bool,
        suffix: impl AsRef<str>,
        processor: impl Into<ResponseProcessorConfig>,
    ) -> Result<Option<ComponentId>> {
        if enabled {
            return self.response(suffix, processor).map(Some);
        }
        Ok(None)
    }

    /// Adds a backend and returns the generated backend ID.
    pub fn backend(
        &mut self,
        suffix: impl AsRef<str>,
        backend: impl Into<BackendConfig>,
    ) -> Result<BackendId> {
        let id = self.backend_id(suffix.as_ref())?;
        self.graph.backend(id.clone(), backend.into())?;
        Ok(id)
    }

    /// Conditionally adds a backend and returns the generated backend ID.
    pub fn backend_if(
        &mut self,
        enabled: bool,
        suffix: impl AsRef<str>,
        backend: impl Into<BackendConfig>,
    ) -> Result<Option<BackendId>> {
        if enabled {
            return self.backend(suffix, backend).map(Some);
        }
        Ok(None)
    }

    /// Adds the public profile route using the accumulated processor order.
    pub fn route_with_display_name(
        &mut self,
        backend: BackendId,
        display_name: impl Into<String>,
    ) -> Result<&mut Self> {
        self.graph.profile_entry(
            self.profile_id,
            backend,
            self.request_pipeline.clone(),
            self.response_pipeline.clone(),
            display_name,
        )?;
        Ok(self)
    }

    /// Finishes graph construction and returns the generated graph fragment.
    pub fn finish(self) -> GraphConfig {
        self.graph
    }

    // Builds a stable component ID scoped by the public profile ID.
    fn component_id(&self, suffix: &str) -> Result<ComponentId> {
        Ok(ComponentId::new(format!(
            "{}-{suffix}",
            self.profile_id.as_str()
        ))?)
    }

    // Builds a stable backend ID scoped by the public profile ID.
    fn backend_id(&self, suffix: &str) -> Result<BackendId> {
        Ok(BackendId::new(format!(
            "{}-{suffix}",
            self.profile_id.as_str()
        ))?)
    }
}
