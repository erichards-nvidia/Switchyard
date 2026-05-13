// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed intake request metadata and per-request intake state.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use switchyard_core::{ChatRequest, ChatRequestType};

pub const PROXY_SESSION_ID_HEADER: &str = "proxy_x_session_id";
pub const INTAKE_ENABLED_HEADER: &str = "x-switchyard-intake-enabled";
pub const INTAKE_APP_HEADER: &str = "x-switchyard-intake-app";
pub const INTAKE_TASK_HEADER: &str = "x-switchyard-intake-task";

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct IntakeRequestMetadata {
    pub enabled: Option<bool>,
    pub app: Option<String>,
    pub task: Option<String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RequestMetadata {
    pub session_id: Option<String>,
    pub intake: IntakeRequestMetadata,
}

impl RequestMetadata {
    pub fn from_headers(headers: &BTreeMap<String, String>) -> Self {
        let normalized = headers
            .iter()
            .map(|(name, value)| (name.to_ascii_lowercase(), value.as_str()))
            .collect::<BTreeMap<_, _>>();
        Self {
            session_id: header_value(&normalized, PROXY_SESSION_ID_HEADER),
            intake: IntakeRequestMetadata {
                enabled: parse_bool(header_value(&normalized, INTAKE_ENABLED_HEADER).as_deref()),
                app: header_value(&normalized, INTAKE_APP_HEADER),
                task: header_value(&normalized, INTAKE_TASK_HEADER),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IntakeRequestState {
    pub started_at_ms: i64,
    pub inbound_format: ChatRequestType,
    pub session_id: Option<String>,
    pub skip: bool,
    pub request_snapshot: Option<ChatRequest>,
}

impl IntakeRequestState {
    pub fn skipped(&self) -> bool {
        self.skip
    }
}

fn header_value(headers: &BTreeMap<String, &str>, name: &str) -> Option<String> {
    headers
        .get(name)
        .copied()
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn parse_bool(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("true") => Some(true),
        Some("false") => Some(false),
        _ => None,
    }
}
