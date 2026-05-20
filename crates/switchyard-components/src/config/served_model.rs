// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public model entry advertised by the Rust server.

use serde::{Deserialize, Serialize};
use switchyard_core::ModelId;

/// Minimal `/v1/models` entry derived from the runtime route table.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ServedModel {
    /// Public model or route ID accepted in inbound request bodies.
    pub id: ModelId,
    /// Human-readable label shown by CLI startup logs and `/v1/models`.
    pub display_name: String,
}

impl ServedModel {
    /// Creates a served model entry with only server-facing metadata.
    pub fn new(id: ModelId, display_name: impl Into<String>) -> Self {
        Self {
            id,
            display_name: display_name.into(),
        }
    }
}
