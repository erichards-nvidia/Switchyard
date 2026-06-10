// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! No-op profile for local smoke tests and benchmark harnesses.

use async_trait::async_trait;
use serde_json::json;
use switchyard_core::{ChatRequest, ChatResponse, Result};

use crate::{profile_config, Profile, ProfileConfig};

/// Config for a no-op profile.
#[profile_config("noop")]
pub struct NoopProfileConfig {}

impl ProfileConfig for NoopProfileConfig {
    type Runtime = NoopProfile;

    /// Builds the no-op runtime profile.
    fn build(&self) -> Result<Self::Runtime> {
        Ok(NoopProfile {})
    }
}

/// Profile that returns a deterministic local response without calling an upstream model.
pub struct NoopProfile {}

#[async_trait]
impl Profile for NoopProfile {
    /// Leaves the request unchanged for hook-level inspection.
    async fn process(&self, request: ChatRequest) -> Result<ChatRequest> {
        Ok(request)
    }

    /// Leaves the response unchanged after no-op response creation.
    async fn rprocess(&self, response: ChatResponse) -> Result<ChatResponse> {
        Ok(response)
    }

    /// Returns a deterministic OpenAI-compatible chat completion.
    async fn run(&self, request: ChatRequest) -> Result<ChatResponse> {
        let model = request.model().unwrap_or("switchyard/noop");
        self.rprocess(ChatResponse::openai_completion(json!({
            "id": "switchyard-noop",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        })))
        .await
    }
}
