// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-side stats processor.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use switchyard_core::{
    ChatRequest, LlmTarget, LlmTargetId, ProxyContext, RequestProcessor, Result,
};

use super::config::RequestProcessorConfigSpec;
use crate::config::ComponentCatalog;
use crate::stats::StatsRequestStart;

/// Declarative config for the request-side stats processor.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatsRequestProcessorConfig {}

impl RequestProcessorConfigSpec for StatsRequestProcessorConfig {
    fn build(
        &self,
        _components: &ComponentCatalog,
        _resolved_targets: &BTreeMap<LlmTargetId, LlmTarget>,
    ) -> Result<Arc<dyn RequestProcessor>> {
        Ok(Arc::new(StatsRequestProcessor))
    }
}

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
