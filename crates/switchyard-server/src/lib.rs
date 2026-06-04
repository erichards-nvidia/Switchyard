// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reserved crate for the next Rust server implementation.
//!
//! The previous config-graph-backed server was removed with the legacy
//! route-table design. The next implementation should be built on
//! components-v2 profiles instead of reintroducing table compatibility.

/// Human-readable status used by the placeholder binary and smoke checks.
pub const SERVER_STATUS: &str =
    "switchyard-server is a skeleton; the v2 profile server is not implemented yet";

/// Returns the current implementation status for this reserved crate.
pub fn status() -> &'static str {
    SERVER_STATUS
}
