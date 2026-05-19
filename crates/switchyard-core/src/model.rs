// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model registry records and model capability metadata.

use serde::{Deserialize, Serialize};

use crate::ids::{ModelId, RoutingProfileId};
use crate::types::{ChatRequestType, ChatResponseType};

/// Capability hints advertised for a model entry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// Optional maximum total context window advertised for this model.
    pub max_context_tokens: Option<u64>,
    /// Optional maximum output token limit advertised for this model.
    pub max_output_tokens: Option<u32>,
    /// Whether the model/profile supports streaming responses.
    pub supports_streaming: bool,
    /// Whether the model/profile supports tool-use requests.
    pub supports_tools: bool,
    /// Request wire formats accepted by this model/profile.
    pub request_types: Vec<ChatRequestType>,
    /// Response wire formats this model/profile can emit.
    pub response_types: Vec<ChatResponseType>,
}

/// Registry metadata for a selectable model/profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Public model/profile ID clients use in request bodies.
    pub model_id: ModelId,
    /// Human-friendly label shown in `/v1/models`.
    pub display_name: String,
    /// Optional routing profile metadata for higher-level registries.
    pub routing_profile_id: Option<RoutingProfileId>,
    /// Capability hints advertised with this entry.
    pub capabilities: ModelCapabilities,
}

impl ModelEntry {
    /// Creates a registry entry with default capabilities and no routing profile.
    pub fn new(model_id: ModelId, display_name: impl Into<String>) -> Self {
        Self::route(model_id, display_name)
    }

    /// Creates a registry entry for a server route.
    pub fn route(model_id: ModelId, display_name: impl Into<String>) -> Self {
        Self {
            model_id,
            display_name: display_name.into(),
            routing_profile_id: None,
            capabilities: ModelCapabilities::default(),
        }
    }
}
