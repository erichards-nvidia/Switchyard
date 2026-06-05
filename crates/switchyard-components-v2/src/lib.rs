// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental components-v2 crate for the flatter profile-owned design.
//!
//! This crate is intentionally separate from `switchyard-components` so the
//! rewrite shape can evolve without contaminating the production config graph.

mod backend;
mod profile;
pub mod profiles;

pub use profile::Profile;
pub use profiles::{
    PassthroughProfile, PassthroughProfileConfig, RandomRoutingProfile, RandomRoutingProfileConfig,
};
pub use switchyard_components_v2_macros::ProfileConfig;
