// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profile contracts for compiling user-facing routing profiles.

mod advanced;
mod builder;
mod config;
mod macros;
mod passthrough;
mod random_routing;
mod spec;

pub use advanced::AdvancedProfileConfig;
pub use config::ProfileConfig;
pub use passthrough::PassthroughProfileConfig;
pub use random_routing::RandomRoutingProfileConfig;
pub use spec::{ProfileConfigSpec, ProfileContext};

#[doc(hidden)]
pub mod __private {
    //! Hidden support items used by exported profile macros.

    pub use super::builder::ProfilePipelineBuilder;
}
