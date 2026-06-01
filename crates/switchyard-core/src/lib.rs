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
//! and concrete profiles should live in sibling crates. This crate owns only the
//! stable types and traits those crates compose around.

pub mod backend;
pub mod context;
pub mod error;
pub mod ids;
pub mod pipeline;
pub mod roles;
pub mod switchyard;
pub mod types;

pub use backend::*;
pub use context::*;
pub use error::*;
pub use ids::*;
pub use pipeline::*;
pub use roles::*;
pub use switchyard::*;
pub use types::*;
