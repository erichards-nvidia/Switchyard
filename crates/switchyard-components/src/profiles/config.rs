// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tagged enum for all user-facing profile configs.

use super::{AdvancedProfileConfig, PassthroughProfileConfig, RandomRoutingProfileConfig};

crate::define_profile_configs! {
    /// User-facing routing profile config.
    ///
    /// Each variant owns the low-level processor, backend, and route graph it
    /// expands into, so users configure profiles instead of graph internals.
    pub enum ProfileConfig {
        "advanced" => Advanced(AdvancedProfileConfig),
        "passthrough" => Passthrough(PassthroughProfileConfig),
        "random-routing" => RandomRouting(RandomRoutingProfileConfig),
    }
}
