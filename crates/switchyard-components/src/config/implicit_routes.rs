// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Helpers for opt-in direct target model-table entries.
//!
//! A target exposed through config can be addressed by both its target ID and
//! its upstream model name, as long as both public aliases are unambiguous.

use switchyard_core::{LlmTargetId, ModelId, Result};

/// One public route alias generated for an exposed target.
pub(super) struct ImplicitTargetRoute {
    /// Public model/profile ID accepted by request dispatch.
    pub(super) model_id: ModelId,
    /// Human label advertised through `/v1/models`.
    pub(super) display_name: String,
    /// Human-readable alias kind used in validation error messages.
    pub(super) public_kind: &'static str,
}

/// Builds the public aliases for one exposed target.
pub(super) fn implicit_target_routes(
    target_id: &LlmTargetId,
    target_model: &ModelId,
) -> Result<Vec<ImplicitTargetRoute>> {
    // The target ID is always a direct alias so users can call `model = "weak"`.
    let target_alias = ModelId::new(target_id.as_str().to_string())?;
    let mut routes = vec![ImplicitTargetRoute {
        model_id: target_alias.clone(),
        display_name: target_model.as_str().to_string(),
        public_kind: "id",
    }];

    if target_alias != *target_model {
        // If the upstream model name differs from the target ID, expose that as
        // an additional alias for OpenAI-compatible clients.
        routes.push(ImplicitTargetRoute {
            model_id: target_model.clone(),
            display_name: target_id.as_str().to_string(),
            public_kind: "model",
        });
    }

    Ok(routes)
}
