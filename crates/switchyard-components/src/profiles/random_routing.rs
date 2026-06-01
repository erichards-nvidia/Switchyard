// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! User-facing random-routing profile config.

use switchyard_core::LlmTargetId;

use crate::backends::{MultiLlmBackendConfig, StatsLlmBackendConfig};
use crate::request_processors::{RandomRoutingRequestProcessorConfig, StatsRequestProcessorConfig};
use crate::response_processors::StatsResponseProcessorConfig;

crate::define_profile! {
    /// Profile that randomly routes requests between strong and weak targets.
    pub profile RandomRoutingProfileConfig as "random-routing" {
        fields {
            /// Target selected when the random draw falls under `strong_probability`.
            pub strong: LlmTargetId,
            /// Target selected when the random draw falls outside `strong_probability`.
            pub weak: LlmTargetId,
            /// Probability of selecting the strong target.
            #[serde(default = "default_strong_probability")]
            pub strong_probability: f64,
            /// Optional deterministic RNG seed for reproducible routing.
            #[serde(default)]
            pub rng_seed: Option<u64>,
            /// Enables request, backend, and response stats for this profile.
            #[serde(default = "default_true")]
            pub stats: bool,
        }

        pipeline |profile, context, pipeline| {
            pipeline.request_if(
                profile.stats,
                "stats-in",
                StatsRequestProcessorConfig::default(),
            )?;

            pipeline.request(
                "route",
                RandomRoutingRequestProcessorConfig {
                    strong_target: profile.strong.clone(),
                    weak_target: profile.weak.clone(),
                    strong_probability: profile.strong_probability,
                    rng_seed: profile.rng_seed,
                },
            )?;

            let router = pipeline.backend(
                "router",
                MultiLlmBackendConfig::new([profile.strong.clone(), profile.weak.clone()])
                    .with_default_target(profile.weak.clone()),
            )?;

            let route_backend = pipeline
                .backend_if(
                    profile.stats,
                    "router-stats",
                    StatsLlmBackendConfig::new(router.clone()),
                )?
                .unwrap_or(router);

            pipeline.response_if(
                profile.stats,
                "stats-out",
                StatsResponseProcessorConfig::default(),
            )?;
            pipeline.route_with_display_name(route_backend, context.profile_id().as_str())?;
            Ok(())
        }
    }
}

/// Default probability matches the existing random-routing processor config.
fn default_strong_probability() -> f64 {
    0.5
}

/// Stats are on by default to match the Python random-routing factory.
fn default_true() -> bool {
    true
}
