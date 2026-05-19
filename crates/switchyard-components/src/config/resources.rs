// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared build-time resources for configured Switchyard components.

use crate::stats::StatsAccumulator;

/// Shared resources used while constructing configured components.
#[derive(Clone, Debug)]
pub struct BuildResources {
    stats_accumulator: StatsAccumulator,
}

impl Default for BuildResources {
    fn default() -> Self {
        Self::new()
    }
}

impl BuildResources {
    /// Creates default shared resources.
    pub fn new() -> Self {
        Self {
            stats_accumulator: StatsAccumulator::new(),
        }
    }

    /// Creates shared resources with a caller-owned stats accumulator.
    pub fn with_stats_accumulator(stats_accumulator: StatsAccumulator) -> Self {
        Self { stats_accumulator }
    }

    /// Returns the stats accumulator shared by configured stats components.
    pub fn stats_accumulator(&self) -> &StatsAccumulator {
        &self.stats_accumulator
    }
}
