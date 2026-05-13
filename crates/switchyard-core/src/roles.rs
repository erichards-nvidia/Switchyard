// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Core async role traits that compose a Switchyard execution chain.

use async_trait::async_trait;

use crate::context::ProxyContext;
use crate::error::Result;
use crate::types::{ChatRequest, ChatRequestType, ChatResponse};

/// Pre-backend middleware that may mutate the request and context.
#[async_trait]
pub trait RequestProcessor: Send + Sync {
    /// Processes a request before it reaches the backend.
    async fn process(&self, ctx: &mut ProxyContext, request: ChatRequest) -> Result<ChatRequest>;

    /// Starts any resources owned by the processor.
    async fn startup(&self) -> Result<()> {
        Ok(())
    }

    /// Stops any resources owned by the processor.
    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }
}

/// Backend abstraction responsible for making the LLM call.
#[async_trait]
pub trait LlmBackend: Send + Sync {
    /// Returns the request formats this backend can accept directly.
    fn supported_request_types(&self) -> &[ChatRequestType];

    /// Calls the backend with the processed request.
    async fn call(&self, ctx: &mut ProxyContext, request: &ChatRequest) -> Result<ChatResponse>;

    /// Starts any resources owned by the backend.
    async fn startup(&self) -> Result<()> {
        Ok(())
    }

    /// Stops any resources owned by the backend.
    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }
}

/// Post-backend middleware that may inspect or mutate the response.
#[async_trait]
pub trait ResponseProcessor: Send + Sync {
    /// Processes a response after the backend returns it.
    async fn process(&self, ctx: &mut ProxyContext, response: ChatResponse)
        -> Result<ChatResponse>;

    /// Starts any resources owned by the response processor.
    async fn startup(&self) -> Result<()> {
        Ok(())
    }

    /// Stops any resources owned by the response processor.
    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }
}
