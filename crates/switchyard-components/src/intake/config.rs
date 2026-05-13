// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Intake sink configuration.

use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntakeQueueFullPolicy {
    #[default]
    Drop,
    Block,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct IntakeSinkConfig {
    pub intake_base_url: Option<String>,
    pub workspace: Option<String>,
    pub user_id: String,
    pub api_key: Option<String>,
    pub max_queue_size: usize,
    pub request_timeout_s: f64,
    pub max_retries: u32,
    pub on_queue_full: IntakeQueueFullPolicy,
}

impl fmt::Debug for IntakeSinkConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IntakeSinkConfig")
            .field("intake_base_url", &self.intake_base_url)
            .field("workspace", &self.workspace)
            .field("user_id", &self.user_id)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("max_queue_size", &self.max_queue_size)
            .field("request_timeout_s", &self.request_timeout_s)
            .field("max_retries", &self.max_retries)
            .field("on_queue_full", &self.on_queue_full)
            .finish()
    }
}

impl Default for IntakeSinkConfig {
    fn default() -> Self {
        Self {
            intake_base_url: None,
            workspace: None,
            user_id: "switchyard".to_string(),
            api_key: None,
            max_queue_size: 1000,
            request_timeout_s: 10.0,
            max_retries: 2,
            on_queue_full: IntakeQueueFullPolicy::Drop,
        }
    }
}

impl IntakeSinkConfig {
    pub fn workspace_or_default(&self) -> &str {
        self.workspace.as_deref().unwrap_or("default")
    }
}
