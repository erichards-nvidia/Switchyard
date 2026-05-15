// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model registry records and model capability metadata.

use serde::{Deserialize, Serialize};

use crate::ids::{BackendId, FactoryId, ModelId, RoutingProfileId};
use crate::types::{ChatRequestType, ChatResponseType};

/// Capability hints advertised for a model entry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub max_context_tokens: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub supports_streaming: bool,
    pub supports_tools: bool,
    pub request_types: Vec<ChatRequestType>,
    pub response_types: Vec<ChatResponseType>,
}

/// Registry metadata for a selectable model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub model_id: ModelId,
    pub display_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factory_id: Option<FactoryId>,
    pub backend_id: BackendId,
    pub routing_profile_id: Option<RoutingProfileId>,
    pub capabilities: ModelCapabilities,
}

impl ModelEntry {
    /// Creates a registry entry with default capabilities and no routing profile.
    pub fn new(
        model_id: ModelId,
        display_name: impl Into<String>,
        factory_id: FactoryId,
        backend_id: BackendId,
    ) -> Self {
        Self {
            model_id,
            display_name: display_name.into(),
            factory_id: Some(factory_id),
            backend_id,
            routing_profile_id: None,
            capabilities: ModelCapabilities::default(),
        }
    }

    /// Creates a registry entry for a chain assembled from typed config rather than a factory.
    pub fn configured_chain(
        model_id: ModelId,
        display_name: impl Into<String>,
        backend_id: BackendId,
    ) -> Self {
        Self {
            model_id,
            display_name: display_name.into(),
            factory_id: None,
            backend_id,
            routing_profile_id: None,
            capabilities: ModelCapabilities::default(),
        }
    }
}
