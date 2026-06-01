// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed route configuration and construction.

mod catalog;
mod graph;
mod implicit_routes;
mod loader;
mod resources;
mod route;
mod switchyard_config;
mod table;
mod target;
mod validation;

pub use crate::profiles::{
    AdvancedProfileConfig, PassthroughProfileConfig, ProfileConfig, ProfileConfigSpec,
    ProfileContext, RandomRoutingProfileConfig,
};
pub use catalog::ComponentCatalog;
pub use graph::GraphConfig;
pub use loader::{
    load_switchyard_config, parse_switchyard_config, parse_switchyard_config_with_env, ConfigFormat,
};
pub use resources::BuildResources;
pub use route::RouteConfig;
pub use switchyard_config::SwitchyardConfig;
pub use table::SwitchyardTable;
pub use target::TargetConfig;

#[doc(hidden)]
pub mod __private {
    //! Hidden support items used by exported config macros.

    pub use crate::profiles::__private::ProfilePipelineBuilder;
}
