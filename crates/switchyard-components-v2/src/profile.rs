// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profile runtime contract for components-v2.

use async_trait::async_trait;
use switchyard_core::{ChatRequest, ChatResponse, Result};

/// Owns one complete Switchyard profile runtime.
///
/// A profile is the v2 runtime unit for Switchyard components. It owns the serving or
/// middleware behavior for one profile: request preparation, optional target selection,
/// backend dispatch when Switchyard owns the call, observability, and response-side
/// cleanup. In the old chain vocabulary, a profile covers the useful behavior of request
/// processing, backend execution, and response processing, but without requiring those
/// stages to be separate trait-object pipelines.
///
/// # Execution model
///
/// [`Profile::run`] is the authoritative serving path. Production callers should use
/// `run()` when they want a completed response. The `process()` and `rprocess()`
/// methods are lifecycle hooks that let a profile expose and test its request-side
/// and response-side behavior in isolation.
///
/// Simple profiles may implement `run()` as:
///
/// ```ignore
/// let prepared = self.process(request).await?;
/// let response = self.backend.call(prepared).await?;
/// self.rprocess(response).await
/// ```
///
/// Stateful profiles do not have to compose the hooks this way. For example, a routing
/// profile may need to keep the selected target local to the same async call that
/// performs backend dispatch. In that case `run()` should execute the equivalent
/// request-side logic directly, keep the decision in a local variable, call the selected
/// backend, and then call `rprocess()` when appropriate.
///
/// # Middleware-only use
///
/// The hook methods exist because Switchyard is not only a serving runtime. Some
/// integrations want Switchyard as a pluggable middleware library around their own
/// transport, model runner, batching layer, or agent runtime. In that shape, the caller
/// can ask a profile to prepare an outbound request with `process()`, send the request
/// themselves, and then pass the returned response through `rprocess()`.
///
/// ```ignore
/// let outbound = profile.process(inbound).await?;
/// let upstream_response = caller_owned_client.send(outbound).await?;
/// let final_response = profile.rprocess(upstream_response).await?;
/// ```
///
/// This middleware-only pattern is valid for profiles whose hook return values contain
/// enough information for the caller to perform the middle step. Profiles that make
/// hidden per-call decisions, such as selecting one backend from many, should document
/// whether `process()` is a dispatchable handoff or only an inspectable request hook.
///
/// # Caller guidance
///
/// Use `run()` for serving and benchmarks. Use `process()` or `rprocess()` only when
/// a caller explicitly wants a hook-level view, such as checking how a profile rewrites
/// a request or normalizes a response. A caller must not assume that calling
/// `process()` and then `run()` will reuse the same routing decision.
///
/// # Implementor guidance
///
/// Keep per-request routing decisions local to `run()` unless the profile explicitly
/// returns enough data for an external caller to perform backend dispatch. If `run()`
/// intentionally bypasses `process()`, document that reason on the concrete profile so
/// future profile authors do not accidentally split state across hooks.
#[async_trait]
pub trait Profile: Send + Sync {
    /// Runs the profile's request-side hook and returns the prepared backend request.
    ///
    /// This method is useful for testing and for integrations that only need to inspect
    /// request mutation, such as model rewriting or static metadata injection. It also
    /// supports middleware-only embedding where the caller wants Switchyard to prepare a
    /// request but wants to send it through a caller-owned HTTP client, model runtime, or
    /// batching layer.
    ///
    /// It is not a generic handoff to backend execution for every profile: routing
    /// profiles may draw randomness, choose a target, and then discard that local
    /// decision because the return value is only a [`ChatRequest`].
    ///
    /// Callers that need a response should prefer [`Profile::run`]. Calling
    /// `process()` before `run()` can execute request-side logic twice for profiles that
    /// make per-call decisions.
    ///
    /// ```ignore
    /// let prepared = profile.process(request).await?;
    /// assert_eq!(prepared.model().as_str(), "selected/backend-model");
    /// ```
    async fn process(&self, request: ChatRequest) -> Result<ChatRequest>;

    /// Runs the profile's response-side hook after a backend response exists.
    ///
    /// The hook receives only the response, so any target-specific state needed for
    /// stats, retries, or routing diagnostics should be handled inside [`Profile::run`]
    /// before or around this call. Many profiles implement this as an identity transform
    /// until they need response normalization. Middleware-only integrations can call this
    /// after their own transport returns so Switchyard still owns response cleanup,
    /// accounting, or format normalization without owning the upstream request.
    ///
    /// ```ignore
    /// let normalized = profile.rprocess(response).await?;
    /// ```
    async fn rprocess(&self, response: ChatResponse) -> Result<ChatResponse>;

    /// Executes the complete profile flow and returns the final response.
    ///
    /// This is the only method that owns the full lifecycle: request preparation,
    /// target/backend selection, backend dispatch, error accounting, usage accounting,
    /// and response-side processing. Implementations may compose through
    /// [`Profile::process`] and [`Profile::rprocess`], or they may inline the
    /// request-side logic when preserving local state is required.
    ///
    /// `run()` should keep per-request mutable state inside the call so concurrent
    /// requests cannot cross-contaminate routing decisions.
    ///
    /// ```ignore
    /// let response = profile.run(request).await?;
    /// ```
    async fn run(&self, request: ChatRequest) -> Result<ChatResponse>;
}
