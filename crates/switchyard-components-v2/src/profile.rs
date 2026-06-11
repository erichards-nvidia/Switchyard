// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profile runtime contracts for components-v2.

use async_trait::async_trait;
use std::collections::BTreeMap;

use switchyard_core::{ChatRequest, ChatRequestType, ChatResponse, RequestId, Result};

/// Explicit per-request metadata passed to v2 profiles.
///
/// Header keys are stored as lowercase ASCII names. Repeated header values are
/// preserved in the original value order because endpoints may need to pass
/// through multi-value headers without silently collapsing them.
#[derive(Clone, Default, Eq, PartialEq)]
pub struct RequestMetadata {
    /// Caller-provided request identifier, when present.
    pub request_id: Option<RequestId>,
    /// Inbound wire format recorded by the endpoint, when present.
    pub inbound_format: Option<ChatRequestType>,
    /// Request headers supplied by the caller, keyed by normalized header name.
    pub headers: BTreeMap<String, Vec<String>>,
}

/// Input object handed to v2 profiles.
///
/// This is the only request carrier in the v2 profile path. It owns the
/// provider-neutral [`ChatRequest`] plus endpoint-supplied metadata such as
/// request IDs, inbound format, and headers. Policy decisions remain local to
/// the profile implementation instead of being hidden in this input object.
#[derive(Clone, PartialEq)]
pub struct ProfileInput {
    /// Provider-neutral chat request entering the profile.
    pub request: ChatRequest,
    /// Endpoint-supplied request metadata.
    pub metadata: RequestMetadata,
}

/// Object-safe serving surface for a complete profile runtime.
///
/// Servers and config-built profile maps use this trait when they need to run
/// an entire profile and receive a final response. It intentionally exposes
/// only `run()` so dynamic dispatch does not erase profile-specific processed
/// state returned by hook-level APIs.
#[async_trait]
pub trait ProfileRunner: Send + Sync {
    /// Executes the complete profile flow and returns the final response.
    async fn run(&self, input: ProfileInput) -> Result<ChatResponse>;
}

/// Typed hook surface for profile authors and embedders.
///
/// These methods support middleware-style integrations that want Switchyard to
/// prepare a request and/or process a response without owning the transport.
/// The associated `ProcessedRequest` type is a profile-owned struct, which lets
/// profiles expose real per-call state, such as a routing decision, without a
/// generic side channel.
#[async_trait]
pub trait ProfileHooks: Send + Sync {
    /// Profile-owned request-side state.
    type ProcessedRequest: Send + Sync;

    /// Runs the profile's request-side hook.
    async fn process(&self, input: ProfileInput) -> Result<Self::ProcessedRequest>;

    /// Runs the profile's response-side hook after a backend response exists.
    async fn rprocess(
        &self,
        processed: &Self::ProcessedRequest,
        response: ChatResponse,
    ) -> Result<ChatResponse>;
}

/// Full authoring contract for a components-v2 profile.
pub trait Profile: ProfileRunner + ProfileHooks {}

impl<T> Profile for T where T: ProfileRunner + ProfileHooks {}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use switchyard_core::ChatRequestType;

    use super::*;

    #[test]
    fn request_metadata_is_plain_data() {
        let metadata = RequestMetadata {
            request_id: None,
            inbound_format: Some(ChatRequestType::OpenAiChat),
            headers: BTreeMap::from([(
                "x-switchyard-trace".to_string(),
                vec!["abc123".to_string()],
            )]),
        };

        assert_eq!(
            metadata
                .headers
                .get("x-switchyard-trace")
                .map(Vec::as_slice),
            Some(&["abc123".to_string()][..])
        );
        assert_eq!(metadata.inbound_format, Some(ChatRequestType::OpenAiChat));
    }

    #[test]
    fn profile_input_is_plain_data() {
        let input = ProfileInput {
            request: ChatRequest::openai_chat(json!({
                "model": "client/model",
                "messages": [],
            })),
            metadata: RequestMetadata {
                request_id: None,
                inbound_format: None,
                headers: BTreeMap::from([(
                    "x-request-source".to_string(),
                    vec!["unit-test".to_string()],
                )]),
            },
        };

        assert_eq!(input.request.model(), Some("client/model"));
        assert_eq!(
            input
                .metadata
                .headers
                .get("x-request-source")
                .map(Vec::as_slice),
            Some(&["unit-test".to_string()][..])
        );
        assert!(input.metadata.request_id.is_none());
    }
}
