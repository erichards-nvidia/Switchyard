// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LLM target configuration shared by routing and factory code.

use serde::{Deserialize, Serialize};

use crate::ids::{LlmTargetId, ModelId};

/// Wire format expected by an LLM target.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendFormat {
    #[default]
    Auto,
    #[serde(rename = "openai")]
    OpenAi,
    Anthropic,
}

/// Optional endpoint overrides for an LLM target.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EndpointConfig {
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub timeout_secs: Option<f64>,
}

/// A concrete upstream model target that routing processors can select.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LlmTarget {
    pub id: LlmTargetId,
    pub model: ModelId,
    pub format: BackendFormat,
    pub endpoint: EndpointConfig,
}

impl LlmTarget {
    /// Creates a target with automatic format detection and no endpoint overrides.
    pub fn new(id: LlmTargetId, model: ModelId) -> Self {
        Self {
            id,
            model,
            format: BackendFormat::Auto,
            endpoint: EndpointConfig::default(),
        }
    }
}
