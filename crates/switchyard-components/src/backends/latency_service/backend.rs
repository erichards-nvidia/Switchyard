// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime backend for latency-service-aware routing.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use switchyard_core::{
    ChatRequest, ChatRequestType, ChatResponse, LlmBackend, LlmTargetId, ProxyContext, Result,
    SwitchyardError,
};
use tokio::sync::watch;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

use super::config::LatencyServiceBackendConfig;
use super::health::{EndpointHealth, HealthPoller, SharedHealthCache};
use super::selection::{select_endpoint, SelectedEndpoint};
use crate::backends::multi::{LlmTargetBackend, MultiLlmBackend};

/// Typed context record for the target selected by `LatencyServiceBackend`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencyServiceBackendSelection {
    /// Target chosen for the successful backend call.
    pub target_id: LlmTargetId,
    /// Health snapshot that caused this target to be selected.
    pub health: EndpointHealth,
    /// Number of target-call attempts made before the successful response.
    pub attempts: usize,
}

/// Backend that routes to targets using cached Latency Service health verdicts.
pub struct LatencyServiceBackend {
    // Keep the original config for debug output and retry policy. Target
    // backends are already materialized into `inner`.
    config: LatencyServiceBackendConfig,
    // MultiLlmBackend owns provider-specific target dispatch after this
    // backend has chosen `ctx.selected_target`.
    inner: MultiLlmBackend,
    // Shared health cache is updated by both explicit tests/control-plane calls
    // and the background poller.
    cache: SharedHealthCache,
    poller: HealthPoller,
    // Readiness means at least one poll succeeded; failures reset health but do
    // not make stale healthy endpoints look usable.
    poll_count: Arc<AtomicU64>,
    // The poll task is optional so startup/shutdown are idempotent across
    // Switchyard lifecycle calls.
    poll_task: Mutex<Option<PollTask>>,
}

impl LatencyServiceBackend {
    /// Creates a backend from latency-service config and concrete target backends.
    pub fn new(
        config: LatencyServiceBackendConfig,
        target_backends: impl IntoIterator<Item = LlmTargetBackend>,
    ) -> Result<Self> {
        let target_backends = target_backends.into_iter().collect::<Vec<_>>();
        validate_target_backends_match_config(&config, &target_backends)?;

        let cache = Arc::new(RwLock::new(config.initial_health().into_iter().collect()));
        let poller = HealthPoller::new(
            &config.latency_service_url,
            config.targets.clone(),
            Arc::clone(&cache),
            config.poll_interval()?,
            config.poll_timeout()?,
        )?;

        Ok(Self {
            config,
            inner: MultiLlmBackend::new(target_backends)?,
            cache,
            poller,
            poll_count: Arc::new(AtomicU64::new(0)),
            poll_task: Mutex::new(None),
        })
    }

    /// Returns true once at least one health poll has completed successfully.
    pub fn is_ready(&self) -> bool {
        self.poll_count.load(Ordering::Acquire) > 0
    }

    /// Returns a copy of the current health cache.
    pub fn health_snapshot(&self) -> BTreeMap<LlmTargetId, EndpointHealth> {
        self.cache.read().clone()
    }

    /// Applies externally supplied health for a known target.
    ///
    /// The built-in poller uses the same cache, but exposing this lets tests and
    /// external control-plane integrations drive the backend without adding a
    /// second routing abstraction.
    pub fn update_health(&self, target_id: LlmTargetId, health: EndpointHealth) -> Result<()> {
        let mut cache = self.cache.write();
        let Some(entry) = cache.get_mut(&target_id) else {
            return Err(SwitchyardError::InvalidConfig(format!(
                "latency_service target {target_id} is not configured"
            )));
        };
        *entry = health;
        Ok(())
    }

    /// Performs one health poll and updates readiness on success.
    pub async fn poll_once(&self) -> Result<()> {
        match self.poller.poll_once().await {
            Ok(()) => {
                self.poll_count.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            Err(error) => {
                self.poller.reset_to_unknown();
                Err(error)
            }
        }
    }

    fn select(&self, excluded: &BTreeSet<LlmTargetId>) -> Result<SelectedEndpoint> {
        let snapshot = self.cache.read();
        select_endpoint(&snapshot, excluded)
    }
}

impl fmt::Debug for LatencyServiceBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LatencyServiceBackend")
            .field("latency_service_url", &self.config.latency_service_url)
            .field("targets", &self.config.targets)
            .field("max_retries", &self.config.max_retries)
            .field("is_ready", &self.is_ready())
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl LlmBackend for LatencyServiceBackend {
    fn supported_request_types(&self) -> &[ChatRequestType] {
        self.inner.supported_request_types()
    }

    async fn call(&self, ctx: &mut ProxyContext, request: &ChatRequest) -> Result<ChatResponse> {
        let mut tried = BTreeSet::new();
        let empty_excluded = BTreeSet::new();
        let mut last_error = None;

        for attempt in 0..=self.config.max_retries {
            // Prefer untried targets while alternatives remain. Once every
            // target has failed, allow reselection so extra retry budget can
            // still absorb transient errors on small pools.
            let excluded = if tried.len() < self.config.targets.len() {
                &tried
            } else {
                &empty_excluded
            };
            let selected = self.select(excluded)?;
            tried.insert(selected.target_id.clone());

            // MultiLlmBackend reads `selected_target` and performs the actual
            // provider call, including model rewrite to the target's model.
            ctx.selected_target = Some(selected.target_id.clone());

            match self.inner.call(ctx, request).await {
                Ok(response) => {
                    let attempts = attempt + 1;
                    let _ = ctx.insert(LatencyServiceBackendSelection {
                        target_id: selected.target_id,
                        health: selected.health,
                        attempts,
                    });
                    return Ok(response);
                }
                Err(error) => {
                    tracing::warn!(
                        target_id = %selected.target_id,
                        attempt = attempt + 1,
                        error = %error,
                        "latency_service target call failed"
                    );
                    last_error = Some(error);
                }
            }
        }

        Err(last_error.unwrap_or_else(|| {
            SwitchyardError::Backend(
                "latency_service backend exhausted retries without calling a target".to_string(),
            )
        }))
    }

    async fn startup(&self) -> Result<()> {
        let mut poll_task = self.poll_task.lock().await;
        if poll_task.is_some() {
            return Ok(());
        }

        // Start concrete target backends before exposing the poll loop; a ready
        // health cache should only point at backends that can receive traffic.
        self.inner.startup().await?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = self.poller.clone();
        let poll_count = Arc::clone(&self.poll_count);
        let handle = tokio::spawn(run_poll_loop(poller, poll_count, shutdown_rx));
        *poll_task = Some(PollTask {
            shutdown: shutdown_tx,
            handle,
        });
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        let task = self.poll_task.lock().await.take();
        if let Some(task) = task {
            let _ = task.shutdown.send(true);
            if let Err(error) = task.handle.await {
                return Err(SwitchyardError::Other(format!(
                    "latency_service poller task failed: {error}"
                )));
            }
        }
        self.inner.shutdown().await
    }
}

struct PollTask {
    // Watch is used instead of abort so the task can leave the cache in a
    // consistent state after the current poll completes.
    shutdown: watch::Sender<bool>,
    handle: JoinHandle<()>,
}

async fn run_poll_loop(
    poller: HealthPoller,
    poll_count: Arc<AtomicU64>,
    mut shutdown: watch::Receiver<bool>,
) {
    loop {
        if *shutdown.borrow() {
            return;
        }

        // Poll failures deliberately wipe cached health to `unknown`. That
        // keeps routing available while avoiding stale "healthy" preference.
        match poller.poll_once().await {
            Ok(()) => {
                poll_count.fetch_add(1, Ordering::AcqRel);
            }
            Err(error) => {
                tracing::warn!(error = %error, "latency_service health poll failed");
                poller.reset_to_unknown();
            }
        }

        // Sleeping through `timeout` lets shutdown interrupt the interval
        // without requiring an extra select dependency in this small loop.
        match tokio::time::timeout(poller.poll_interval(), shutdown.changed()).await {
            Ok(Ok(())) => {
                if *shutdown.borrow() {
                    return;
                }
            }
            Ok(Err(_closed)) => return,
            Err(_elapsed) => {}
        }
    }
}

fn validate_target_backends_match_config(
    config: &LatencyServiceBackendConfig,
    target_backends: &[LlmTargetBackend],
) -> Result<()> {
    if target_backends.is_empty() {
        return Err(SwitchyardError::InvalidConfig(
            "latency_service backend requires at least one target".to_string(),
        ));
    }

    // The latency service only knows configured target IDs. A mismatch here
    // would make routing pick a target that MultiLlmBackend cannot serve, or
    // leave a concrete backend permanently unreachable.
    let configured = config.targets.iter().collect::<BTreeSet<_>>();
    if configured.len() != config.targets.len() {
        return Err(SwitchyardError::InvalidConfig(
            "latency_service backend has duplicate target references".to_string(),
        ));
    }

    let built = target_backends
        .iter()
        .map(|target| &target.target().id)
        .collect::<BTreeSet<_>>();
    if configured != built {
        return Err(SwitchyardError::InvalidConfig(format!(
            "latency_service configured targets do not match built target backends; configured={}, built={}",
            format_target_set(&configured),
            format_target_set(&built),
        )));
    }
    Ok(())
}

fn format_target_set(targets: &BTreeSet<&LlmTargetId>) -> String {
    targets
        .iter()
        .map(|target_id| target_id.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}
