// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed route configuration and construction.

mod catalog;
mod implicit_routes;
mod middleware;
mod pipeline;
mod resources;
mod route;
mod served_model;
mod switchyard_config;
mod table;
mod target;
mod validation;

pub use catalog::ComponentCatalog;
pub use middleware::MiddlewareConfig;
pub use pipeline::{BuiltPipelines, PipelineConfig};
pub use resources::BuildResources;
pub use route::RouteConfig;
pub use served_model::ServedModel;
pub use switchyard_config::SwitchyardConfig;
pub use table::SwitchyardTable;
pub use target::TargetConfig;
