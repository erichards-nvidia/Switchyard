// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-side stats processor.

use async_trait::async_trait;
use switchyard_core::{ChatRequest, ProxyContext, RequestProcessor, Result};

use crate::stats::StatsRequestStart;

/// Records request start time for end-to-end latency accounting.
#[derive(Clone, Copy, Debug, Default)]
pub struct StatsRequestProcessor;

#[async_trait]
impl RequestProcessor for StatsRequestProcessor {
    async fn process(&self, ctx: &mut ProxyContext, request: ChatRequest) -> Result<ChatRequest> {
        ctx.insert(StatsRequestStart::now());
        Ok(request)
    }
}
