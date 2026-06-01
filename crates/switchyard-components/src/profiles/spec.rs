// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Traits and contexts implemented by concrete profile config types.

use switchyard_core::{ProfileId, Result};

use crate::config::{ComponentCatalog, GraphConfig};

/// Read-only context available while validating or compiling one profile config.
#[derive(Clone, Copy)]
pub struct ProfileContext<'a> {
    profile_id: &'a ProfileId,
    components: &'a ComponentCatalog,
}

impl<'a> ProfileContext<'a> {
    /// Creates profile context for one profile ID and shared component catalog.
    pub fn new(profile_id: &'a ProfileId, components: &'a ComponentCatalog) -> Self {
        Self {
            profile_id,
            components,
        }
    }

    /// Returns the profile ID currently being validated.
    pub fn profile_id(&self) -> &'a ProfileId {
        self.profile_id
    }

    /// Returns shared component definitions visible to the profile.
    pub fn components(&self) -> &'a ComponentCatalog {
        self.components
    }
}

/// Validates a profile-generated graph fragment against shared top-level components.
///
/// Profile fragments normally contain only generated processors, backends, and
/// routes. They still need the user-declared target and endpoint catalog to run
/// component-level validation, so macro-generated profiles validate by merging
/// the fragment into a temporary graph before returning it.
#[doc(hidden)]
pub fn validate_profile_graph_fragment(
    context: &ProfileContext<'_>,
    fragment: &GraphConfig,
) -> Result<()> {
    let mut graph = GraphConfig {
        components: context.components().clone(),
        ..GraphConfig::empty()
    };
    graph.merge(fragment.clone())?;
    graph.validate()
}

/// Contract implemented by every user-facing profile config.
///
/// Implementations compile the profile into a `GraphConfig` containing only the
/// internal processors, backends, and routes needed to run that profile.
/// Validation is derived from that generated graph so profile definitions do
/// not duplicate target, backend, route, or processor checks.
pub trait ProfileConfigSpec {
    /// Compiles this profile into the internal graph config shape.
    fn compile_graph(&self, context: &ProfileContext<'_>) -> Result<GraphConfig>;

    /// Validates the generated graph without constructing runtime components.
    fn validate(&self, context: &ProfileContext<'_>) -> Result<()> {
        self.build_graph(context).map(|_| ())
    }

    /// Compiles and validates this profile into the internal graph config shape.
    fn build_graph(&self, context: &ProfileContext<'_>) -> Result<GraphConfig> {
        let graph = self.compile_graph(context)?;
        validate_profile_graph_fragment(context, &graph)?;
        Ok(graph)
    }
}
