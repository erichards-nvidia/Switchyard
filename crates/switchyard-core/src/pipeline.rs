// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordered request and response processor pipelines.

use std::sync::Arc;

use async_trait::async_trait;

use crate::context::ProxyContext;
use crate::error::Result;
use crate::roles::{RequestProcessor, ResponseProcessor};
use crate::types::{ChatRequest, ChatResponse};

/// Ordered request middleware chain with lifecycle handling.
#[derive(Clone, Default)]
pub struct RequestPipeline {
    processors: Vec<Arc<dyn RequestProcessor>>,
}

impl RequestPipeline {
    /// Builds a request pipeline from processors in execution order.
    pub fn new(processors: impl IntoIterator<Item = Arc<dyn RequestProcessor>>) -> Self {
        Self {
            processors: processors.into_iter().collect(),
        }
    }

    /// Creates a request pipeline with no processors.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Appends a request processor and returns the updated pipeline.
    pub fn then(mut self, processor: Arc<dyn RequestProcessor>) -> Self {
        self.processors.push(processor);
        self
    }

    /// Returns processors in execution order.
    pub fn processors(&self) -> &[Arc<dyn RequestProcessor>] {
        &self.processors
    }

    /// Runs each request processor in order.
    pub async fn process(
        &self,
        ctx: &mut ProxyContext,
        mut request: ChatRequest,
    ) -> Result<ChatRequest> {
        for processor in &self.processors {
            request = processor.process(ctx, request).await?;
        }
        Ok(request)
    }

    /// Starts processors in order and rolls back already-started processors on failure.
    pub async fn startup(&self) -> Result<()> {
        let mut started: Vec<&Arc<dyn RequestProcessor>> = Vec::new();
        for processor in &self.processors {
            if let Err(error) = processor.startup().await {
                for started_processor in started.into_iter().rev() {
                    let _ = started_processor.shutdown().await;
                }
                return Err(error);
            }
            started.push(processor);
        }
        Ok(())
    }

    /// Shuts processors down in reverse order while preserving the first error.
    pub async fn shutdown(&self) -> Result<()> {
        let mut first_error = None;
        for processor in self.processors.iter().rev() {
            if let Err(error) = processor.shutdown().await {
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

#[async_trait]
impl RequestProcessor for RequestPipeline {
    async fn process(&self, ctx: &mut ProxyContext, request: ChatRequest) -> Result<ChatRequest> {
        RequestPipeline::process(self, ctx, request).await
    }

    async fn startup(&self) -> Result<()> {
        RequestPipeline::startup(self).await
    }

    async fn shutdown(&self) -> Result<()> {
        RequestPipeline::shutdown(self).await
    }
}

/// Ordered response middleware chain with lifecycle handling.
#[derive(Clone, Default)]
pub struct ResponsePipeline {
    processors: Vec<Arc<dyn ResponseProcessor>>,
}

impl ResponsePipeline {
    /// Builds a response pipeline from processors in execution order.
    pub fn new(processors: impl IntoIterator<Item = Arc<dyn ResponseProcessor>>) -> Self {
        Self {
            processors: processors.into_iter().collect(),
        }
    }

    /// Creates a response pipeline with no processors.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Appends a response processor and returns the updated pipeline.
    pub fn then(mut self, processor: Arc<dyn ResponseProcessor>) -> Self {
        self.processors.push(processor);
        self
    }

    /// Returns processors in execution order.
    pub fn processors(&self) -> &[Arc<dyn ResponseProcessor>] {
        &self.processors
    }

    /// Runs each response processor in order.
    pub async fn process(
        &self,
        ctx: &mut ProxyContext,
        mut response: ChatResponse,
    ) -> Result<ChatResponse> {
        for processor in &self.processors {
            response = processor.process(ctx, response).await?;
        }
        Ok(response)
    }

    /// Starts processors in order and rolls back already-started processors on failure.
    pub async fn startup(&self) -> Result<()> {
        let mut started: Vec<&Arc<dyn ResponseProcessor>> = Vec::new();
        for processor in &self.processors {
            if let Err(error) = processor.startup().await {
                for started_processor in started.into_iter().rev() {
                    let _ = started_processor.shutdown().await;
                }
                return Err(error);
            }
            started.push(processor);
        }
        Ok(())
    }

    /// Shuts processors down in reverse order while preserving the first error.
    pub async fn shutdown(&self) -> Result<()> {
        let mut first_error = None;
        for processor in self.processors.iter().rev() {
            if let Err(error) = processor.shutdown().await {
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

#[async_trait]
impl ResponseProcessor for ResponsePipeline {
    async fn process(
        &self,
        ctx: &mut ProxyContext,
        response: ChatResponse,
    ) -> Result<ChatResponse> {
        ResponsePipeline::process(self, ctx, response).await
    }

    async fn startup(&self) -> Result<()> {
        ResponsePipeline::startup(self).await
    }

    async fn shutdown(&self) -> Result<()> {
        ResponsePipeline::shutdown(self).await
    }
}
