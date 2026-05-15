// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed chain configuration and construction.

mod catalog;
mod chain;
mod middleware;
mod pipeline;
mod resources;
mod switchyard_config;
mod table;
mod validation;

pub use catalog::ComponentCatalog;
pub use chain::ChainConfig;
pub use middleware::MiddlewareConfig;
pub use pipeline::PipelineConfig;
pub use resources::BuildResources;
pub use switchyard_config::SwitchyardConfig;
pub use table::SwitchyardTable;
