// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profile implementations in the flatter components-v2 design.

mod latency_service;
mod passthrough;
mod random_routing;

pub use latency_service::{
    EndpointHealth, EndpointHealthStatus, LatencyServiceProfile, LatencyServiceProfileConfig,
};
pub use passthrough::{PassthroughProfile, PassthroughProfileConfig};
pub use random_routing::{RandomRoutingProfile, RandomRoutingProfileConfig};
