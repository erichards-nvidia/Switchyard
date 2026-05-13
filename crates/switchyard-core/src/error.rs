// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error types used by the Rust core contracts.

use thiserror::Error;

use crate::ids::{BackendId, FactoryId, InvalidId, ModelId};
use crate::types::ChatRequestType;

/// Result alias for core Switchyard operations.
pub type Result<T> = std::result::Result<T, SwitchyardError>;

/// Shared error enum for configuration, registry, processor, and backend failures.
#[derive(Debug, Error)]
pub enum SwitchyardError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error(transparent)]
    InvalidId(#[from] InvalidId),

    #[error("{kind} {id:?} is already registered")]
    DuplicateRegistration { kind: &'static str, id: String },

    #[error("no model registered for {model}")]
    ModelNotFound { model: ModelId },

    #[error("no backend registered for {backend}")]
    BackendNotFound { backend: BackendId },

    #[error("no middleware factory registered for {factory}")]
    FactoryNotFound { factory: FactoryId },

    #[error("middleware bundle is missing required {component}")]
    MissingBundleComponent { component: &'static str },

    #[error("{component} does not support request type {request_type:?}")]
    UnsupportedRequestType {
        component: String,
        request_type: ChatRequestType,
    },

    #[error("processor failed: {0}")]
    Processor(String),

    #[error("backend failed: {0}")]
    Backend(String),

    #[error("upstream failed: {0}")]
    Upstream(String),

    #[error("{0}")]
    Other(String),
}
