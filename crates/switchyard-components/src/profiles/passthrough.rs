// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! User-facing passthrough profile config.

use switchyard_core::{BackendFormat, LlmTargetId, SwitchyardError};

use crate::backends::{AnthropicNativeBackendConfig, OpenAiNativeBackendConfig};

crate::define_profile! {
    /// Profile that exposes one target through its native backend without routing.
    pub profile PassthroughProfileConfig as "passthrough" {
        fields {
            /// Shared target ID to serve through this profile.
            pub target: LlmTargetId,
        }

        pipeline |profile, context, pipeline| {
            let target = context.components().target(&profile.target)?;
            let backend = match target.format {
                BackendFormat::OpenAi => pipeline.backend(
                    "backend",
                    OpenAiNativeBackendConfig {
                        target: profile.target.clone(),
                    },
                )?,
                BackendFormat::Anthropic => pipeline.backend(
                    "backend",
                    AnthropicNativeBackendConfig {
                        target: profile.target.clone(),
                    },
                )?,
                BackendFormat::Auto => {
                    return Err(SwitchyardError::InvalidConfig(format!(
                        "passthrough profile {} target {} must have a concrete backend format",
                        context.profile_id().as_str(),
                        profile.target.as_str()
                    )));
                }
            };
            pipeline.route_with_display_name(backend, target.model.as_str())?;
            Ok(())
        }
    }
}
