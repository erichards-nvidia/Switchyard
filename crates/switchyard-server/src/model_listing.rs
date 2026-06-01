// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-owned model listing DTOs derived from the runtime table.

use serde::{Deserialize, Serialize};
use switchyard_components::SwitchyardTable;
use switchyard_core::ModelId;

/// Minimal `/v1/models` entry derived from the runtime route table.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) struct ServedModel {
    /// Public model or route ID accepted in inbound request bodies.
    pub id: ModelId,
    /// Human-readable label shown by CLI startup logs and `/v1/models`.
    pub display_name: String,
}

impl ServedModel {
    /// Creates a served model entry with only server-facing metadata.
    pub(crate) fn new(id: ModelId, display_name: impl Into<String>) -> Self {
        Self {
            id,
            display_name: display_name.into(),
        }
    }
}

/// Converts generic table metadata into server-facing model listing entries.
pub(crate) fn model_listings(table: &SwitchyardTable) -> Vec<ServedModel> {
    table
        .model_entries()
        .into_iter()
        .map(|(id, display_name)| ServedModel::new(id, display_name))
        .collect()
}
