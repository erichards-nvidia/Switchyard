// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Advanced profile that preserves the detailed graph config shape.
//!
//! This is the escape hatch for tests and advanced deployments that need to
//! specify processors, backends, and routes directly while the public config
//! moves toward endpoint/target/profile declarations.

use switchyard_core::Result;

use super::{ProfileConfigSpec, ProfileContext};
use crate::config::GraphConfig;

/// Detailed graph profile for power users and internal tests.
pub type AdvancedProfileConfig = GraphConfig;

impl ProfileConfigSpec for AdvancedProfileConfig {
    /// Emits the detailed graph config as an internal graph fragment.
    fn compile_graph(&self, _context: &ProfileContext<'_>) -> Result<GraphConfig> {
        Ok(self.clone())
    }
}
