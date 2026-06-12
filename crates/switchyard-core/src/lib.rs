// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Core contracts for Switchyard's Rust implementation.
//!
//! This crate owns provider-agnostic values, IDs, errors, context storage, and
//! legacy role traits used while Python compatibility code is still present.
//! New Rust orchestration lives in components-v2 profiles instead of a generic
//! core chain executor.

pub mod backend;
pub mod context;
pub mod error;
pub mod ids;
pub mod roles;
pub mod types;

pub use backend::*;
pub use context::*;
pub use error::*;
pub use ids::*;
pub use roles::*;
pub use types::*;
