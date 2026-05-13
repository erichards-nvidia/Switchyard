// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Core contracts for Switchyard's Rust implementation.
//!
//! This crate owns the provider-agnostic request execution contract:
//!
//! ```text
//! [RequestProcessor*] -> LlmBackend -> [ResponseProcessor*]
//! ```
//!
//! Provider-specific SDK clients, HTTP endpoints, CLI launchers, translation,
//! and concrete recipes should live in sibling crates. This crate owns only the
//! stable types and traits those crates compose around.

pub mod backend;
pub mod bundle;
pub mod context;
pub mod error;
pub mod ids;
pub mod model;
pub mod pipeline;
pub mod registry;
pub mod roles;
pub mod switchyard;
pub mod types;

pub use backend::*;
pub use bundle::*;
pub use context::*;
pub use error::*;
pub use ids::*;
pub use model::*;
pub use pipeline::*;
pub use registry::*;
pub use roles::*;
pub use switchyard::*;
pub use types::*;
