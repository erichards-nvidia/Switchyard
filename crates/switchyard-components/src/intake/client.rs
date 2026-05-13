// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Intake payload sinks.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::Value;
use switchyard_core::{Result, SwitchyardError};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::intake::config::{IntakeQueueFullPolicy, IntakeSinkConfig};

#[async_trait]
pub trait IntakeSink: Send + Sync {
    async fn enqueue(&self, payload: Value) -> Result<()>;

    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone)]
pub struct HttpIntakeSink {
    inner: Arc<HttpIntakeSinkInner>,
}

struct HttpIntakeSinkInner {
    config: IntakeSinkConfig,
    client: reqwest::Client,
    sender: mpsc::Sender<WorkerMessage>,
    receiver: Mutex<Option<mpsc::Receiver<WorkerMessage>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
    closed: AtomicBool,
    dropped: AtomicU64,
}

enum WorkerMessage {
    Payload(Value),
    Shutdown,
}

impl HttpIntakeSink {
    pub fn new(config: IntakeSinkConfig) -> Result<Self> {
        validate_config(&config)?;
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs_f64(config.request_timeout_s))
            .build()
            .map_err(|error| {
                SwitchyardError::InvalidConfig(format!(
                    "failed to build intake HTTP client: {error}"
                ))
            })?;
        let (sender, receiver) = mpsc::channel(config.max_queue_size);
        Ok(Self {
            inner: Arc::new(HttpIntakeSinkInner {
                config,
                client,
                sender,
                receiver: Mutex::new(Some(receiver)),
                handle: Mutex::new(None),
                closed: AtomicBool::new(false),
                dropped: AtomicU64::new(0),
            }),
        })
    }

    pub fn config(&self) -> &IntakeSinkConfig {
        &self.inner.config
    }

    fn ensure_worker(&self) -> Result<()> {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(SwitchyardError::InvalidConfig(
                "HttpIntakeSink is closed".to_string(),
            ));
        }

        let mut handle = self.inner.handle.lock();
        if handle.as_ref().is_some_and(|handle| !handle.is_finished()) {
            return Ok(());
        }
        if handle.as_ref().is_some_and(JoinHandle::is_finished) {
            return Err(SwitchyardError::Other(
                "intake worker stopped unexpectedly".to_string(),
            ));
        }

        let receiver = self.inner.receiver.lock().take().ok_or_else(|| {
            SwitchyardError::Other("intake worker receiver is unavailable".to_string())
        })?;
        let config = self.inner.config.clone();
        let client = self.inner.client.clone();
        let runtime = tokio::runtime::Handle::try_current().map_err(|error| {
            SwitchyardError::InvalidConfig(format!(
                "HttpIntakeSink enqueue requires a Tokio runtime: {error}"
            ))
        })?;
        *handle = Some(runtime.spawn(worker_loop(config, client, receiver)));
        Ok(())
    }
}

impl fmt::Debug for HttpIntakeSink {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpIntakeSink")
            .field("config", &self.inner.config)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl IntakeSink for HttpIntakeSink {
    async fn enqueue(&self, payload: Value) -> Result<()> {
        self.ensure_worker()?;
        match self.inner.config.on_queue_full {
            IntakeQueueFullPolicy::Block => self
                .inner
                .sender
                .send(WorkerMessage::Payload(payload))
                .await
                .map_err(|_| SwitchyardError::Other("intake worker is closed".to_string())),
            IntakeQueueFullPolicy::Drop => {
                match self.inner.sender.try_send(WorkerMessage::Payload(payload)) {
                    Ok(()) => Ok(()),
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        let dropped = self.inner.dropped.fetch_add(1, Ordering::Relaxed) + 1;
                        tracing::warn!(
                            max_queue_size = self.inner.config.max_queue_size,
                            dropped,
                            "intake queue full; dropping payload"
                        );
                        Ok(())
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => Err(SwitchyardError::Other(
                        "intake worker is closed".to_string(),
                    )),
                }
            }
        }
    }

    async fn shutdown(&self) -> Result<()> {
        if self.inner.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }

        let handle = self.inner.handle.lock().take();
        if handle.is_none() {
            self.inner.receiver.lock().take();
            return Ok(());
        }

        let _ignored = self.inner.sender.send(WorkerMessage::Shutdown).await;
        if let Some(handle) = handle {
            handle.await.map_err(|error| {
                SwitchyardError::Other(format!("intake worker join failed: {error}"))
            })?;
        }
        Ok(())
    }
}

async fn worker_loop(
    config: IntakeSinkConfig,
    client: reqwest::Client,
    mut receiver: mpsc::Receiver<WorkerMessage>,
) {
    while let Some(message) = receiver.recv().await {
        match message {
            WorkerMessage::Payload(payload) => {
                if let Err(error) = post_with_retries(&config, &client, &payload).await {
                    tracing::warn!(
                        error = %error,
                        "intake worker failed while posting payload; dropping"
                    );
                }
            }
            WorkerMessage::Shutdown => return,
        }
    }
}

async fn post_with_retries(
    config: &IntakeSinkConfig,
    client: &reqwest::Client,
    payload: &Value,
) -> Result<()> {
    let mut attempt = 0;
    loop {
        match post_once(config, client, payload).await {
            Ok(()) => return Ok(()),
            Err(error) if attempt < config.max_retries => {
                attempt += 1;
                tracing::debug!(
                    error = %error,
                    attempt,
                    max_retries = config.max_retries,
                    "retrying intake payload POST"
                );
            }
            Err(error) => return Err(error),
        }
    }
}

async fn post_once(
    config: &IntakeSinkConfig,
    client: &reqwest::Client,
    payload: &Value,
) -> Result<()> {
    let mut request = client.post(entries_url(config)).json(payload);
    if let Some(api_key) = config.api_key.as_deref() {
        request = request.bearer_auth(api_key);
    }
    let response = request.send().await.map_err(|error| {
        SwitchyardError::Upstream(format!("intake payload POST failed: {error}"))
    })?;
    let status = response.status();
    if status.is_success() {
        return Ok(());
    }
    let body = match response.text().await {
        Ok(body) => body,
        Err(error) => format!("<failed to read intake error body: {error}>"),
    };
    Err(SwitchyardError::Upstream(format!(
        "intake payload POST returned HTTP {status}: {body}"
    )))
}

fn validate_config(config: &IntakeSinkConfig) -> Result<()> {
    if !matches!(config.intake_base_url.as_deref(), Some(base_url) if !base_url.is_empty()) {
        return Err(SwitchyardError::InvalidConfig(
            "intake_base_url is required for HttpIntakeSink".to_string(),
        ));
    }
    if config.max_queue_size == 0 {
        return Err(SwitchyardError::InvalidConfig(
            "intake max_queue_size must be positive".to_string(),
        ));
    }
    if !config.request_timeout_s.is_finite() || config.request_timeout_s <= 0.0 {
        return Err(SwitchyardError::InvalidConfig(format!(
            "intake request_timeout_s must be finite and positive, got {:?}",
            config.request_timeout_s
        )));
    }
    Ok(())
}

fn entries_url(config: &IntakeSinkConfig) -> String {
    let base_url = config
        .intake_base_url
        .as_deref()
        .unwrap_or_default()
        .trim_end_matches('/');
    format!(
        "{base_url}/apis/intake/v2/workspaces/{}/entries",
        percent_encode_path_segment(config.workspace_or_default()),
    )
}

fn percent_encode_path_segment(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                encoded.push(char::from(byte));
            }
            _ => {
                encoded.push('%');
                encoded.push(nibble_to_hex(byte >> 4));
                encoded.push(nibble_to_hex(byte & 0x0f));
            }
        }
    }
    encoded
}

fn nibble_to_hex(value: u8) -> char {
    match value {
        0..=9 => char::from(b'0' + value),
        10..=15 => char::from(b'A' + (value - 10)),
        _ => '?',
    }
}

#[cfg(test)]
mod tests {
    use switchyard_core::Result;

    use super::*;

    #[test]
    fn percent_encodes_workspace_path_segment() -> Result<()> {
        assert_eq!(percent_encode_path_segment("team space"), "team%20space");
        assert_eq!(percent_encode_path_segment("a/b"), "a%2Fb");
        Ok(())
    }
}
