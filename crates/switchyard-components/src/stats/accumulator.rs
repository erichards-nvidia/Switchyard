// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thread-safe stats accumulator and serializable snapshot schema.

use std::cmp::{Ordering, Reverse};
use std::collections::{btree_map::Entry, BTreeMap, BinaryHeap};
use std::sync::Arc;

use parking_lot::{Mutex, MutexGuard};
use serde::{Deserialize, Serialize};
use switchyard_core::Result;

use super::cost::{estimate_cost, CostEstimate};
use super::TokenUsage;

const MAX_LATENCY_SAMPLES: usize = 10_000;

/// Thread-safe stats store shared by stats processors and backend wrappers.
#[derive(Clone, Debug)]
pub struct StatsAccumulator {
    inner: Arc<Mutex<StatsAccumulatorInner>>,
}

impl Default for StatsAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl StatsAccumulator {
    /// Creates an empty stats accumulator.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(StatsAccumulatorInner::default())),
        }
    }

    /// Records a successful backend call.
    pub fn record_success(
        &self,
        model: impl Into<String>,
        backend_latency_ms: Option<f64>,
        tier: Option<&str>,
    ) -> Result<()> {
        let mut inner = self.lock();
        inner.total_requests = inner.total_requests.saturating_add(1);
        let stats = inner.model_stats_mut(model.into());
        stats.calls = stats.calls.saturating_add(1);
        if let Some(tier) = tier {
            stats.tier = Some(tier.to_string());
        }
        if let Some(latency) = backend_latency_ms {
            stats.model_call_latency.record(latency);
        }
        Ok(())
    }

    /// Records a backend error.
    pub fn record_error(&self, model: impl Into<String>, tier: Option<&str>) -> Result<()> {
        let mut inner = self.lock();
        inner.total_requests = inner.total_requests.saturating_add(1);
        inner.total_errors = inner.total_errors.saturating_add(1);
        let stats = inner.model_stats_mut(model.into());
        stats.errors = stats.errors.saturating_add(1);
        if let Some(tier) = tier {
            stats.tier = Some(tier.to_string());
        }
        Ok(())
    }

    /// Records token usage and end-to-end latency for a completed response.
    pub fn record_usage(
        &self,
        model: impl Into<String>,
        usage: TokenUsage,
        total_latency_ms: Option<f64>,
        routing_overhead_ms: Option<f64>,
        tier: Option<&str>,
    ) -> Result<()> {
        let mut inner = self.lock();
        {
            let stats = inner.model_stats_mut(model.into());
            stats.prompt_tokens = stats.prompt_tokens.saturating_add(usage.prompt_tokens);
            stats.completion_tokens = stats
                .completion_tokens
                .saturating_add(usage.completion_tokens);
            stats.cached_tokens = stats.cached_tokens.saturating_add(usage.cached_tokens);
            stats.cache_creation_tokens = stats
                .cache_creation_tokens
                .saturating_add(usage.cache_creation_tokens);
            stats.reasoning_tokens = stats
                .reasoning_tokens
                .saturating_add(usage.reasoning_tokens);
            if let Some(tier) = tier {
                stats.tier = Some(tier.to_string());
            }
            if let Some(latency) = total_latency_ms {
                stats.total_latency.record(latency);
            }
        }
        if let Some(overhead) = routing_overhead_ms {
            inner.routing_overhead.record(overhead);
        }
        Ok(())
    }

    /// Returns a computed snapshot suitable for JSON serialization.
    pub fn snapshot(&self) -> Result<StatsSnapshot> {
        let inner = self.lock().clone();
        Ok(inner.snapshot())
    }

    /// Clears all counters.
    pub fn reset(&self) -> Result<()> {
        let mut inner = self.lock();
        *inner = StatsAccumulatorInner::default();
        Ok(())
    }

    fn lock(&self) -> MutexGuard<'_, StatsAccumulatorInner> {
        self.inner.lock()
    }
}

#[derive(Clone, Debug, Default)]
struct StatsAccumulatorInner {
    by_model: BTreeMap<String, ModelStats>,
    model_order: Vec<String>,
    total_requests: u64,
    total_errors: u64,
    routing_overhead: LatencyHistogram,
}

impl StatsAccumulatorInner {
    fn model_stats_mut(&mut self, model: String) -> &mut ModelStats {
        match self.by_model.entry(model) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                self.model_order.push(entry.key().clone());
                entry.insert(ModelStats::default())
            }
        }
    }

    fn snapshot(&self) -> StatsSnapshot {
        let mut totals = TokenTotals::default();
        for stats in self.by_model.values() {
            totals.prompt = totals.prompt.saturating_add(stats.prompt_tokens);
            totals.completion = totals.completion.saturating_add(stats.completion_tokens);
            totals.cached = totals.cached.saturating_add(stats.cached_tokens);
            totals.cache_creation = totals
                .cache_creation
                .saturating_add(stats.cache_creation_tokens);
            totals.reasoning = totals.reasoning.saturating_add(stats.reasoning_tokens);
        }
        totals.total = totals.prompt.saturating_add(totals.completion);

        let mut models = BTreeMap::new();
        for (model, stats) in &self.by_model {
            let token_total = stats.prompt_tokens.saturating_add(stats.completion_tokens);
            let request_pct = if self.total_requests == 0 {
                0.0
            } else {
                round2(stats.calls as f64 / self.total_requests as f64 * 100.0)
            };
            let token_pct = if totals.total == 0 {
                0.0
            } else {
                round2(token_total as f64 / totals.total as f64 * 100.0)
            };
            let avg_prompt_tokens = if stats.calls == 0 {
                0.0
            } else {
                round2(stats.prompt_tokens as f64 / stats.calls as f64)
            };
            let avg_completion_tokens = if stats.calls == 0 {
                0.0
            } else {
                round2(stats.completion_tokens as f64 / stats.calls as f64)
            };
            let cache_hit_rate = if stats.prompt_tokens == 0 {
                0.0
            } else {
                round4(stats.cached_tokens as f64 / stats.prompt_tokens as f64)
            };

            models.insert(
                model.clone(),
                ModelStatsSnapshot {
                    calls: stats.calls,
                    errors: stats.errors,
                    request_pct,
                    prompt_tokens: stats.prompt_tokens,
                    completion_tokens: stats.completion_tokens,
                    total_tokens: token_total,
                    token_pct,
                    cached_tokens: stats.cached_tokens,
                    cache_creation_tokens: stats.cache_creation_tokens,
                    reasoning_tokens: stats.reasoning_tokens,
                    avg_prompt_tokens,
                    avg_completion_tokens,
                    cache_hit_rate,
                    model_call_latency: stats.model_call_latency.snapshot(),
                    total_latency: stats.total_latency.snapshot(),
                    tier: stats.tier.clone(),
                },
            );
        }

        let total_tokens = totals.total;

        StatsSnapshot {
            total_requests: self.total_requests,
            total_errors: self.total_errors,
            total_tokens: totals,
            tiers: tier_snapshots(
                &self.by_model,
                &self.model_order,
                total_tokens,
                self.total_requests,
            ),
            cost_estimate: estimate_cost(&models),
            models,
            routing_overhead: self.routing_overhead.snapshot(),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct ModelStats {
    calls: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    cache_creation_tokens: u64,
    reasoning_tokens: u64,
    model_call_latency: LatencyHistogram,
    total_latency: LatencyHistogram,
    tier: Option<String>,
}

#[derive(Clone, Debug)]
struct LatencyHistogram {
    count: u64,
    total_ms: f64,
    min_ms: f64,
    max_ms: f64,
    samples: BinaryHeap<Reverse<LatencySample>>,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self {
            count: 0,
            total_ms: 0.0,
            min_ms: f64::INFINITY,
            max_ms: 0.0,
            samples: BinaryHeap::new(),
        }
    }
}

impl LatencyHistogram {
    fn record(&mut self, latency_ms: f64) {
        if !latency_ms.is_finite() {
            tracing::debug!(latency_ms, "dropping non-finite latency sample");
            return;
        }
        let latency_ms = latency_ms.max(0.0);
        self.count = self.count.saturating_add(1);
        self.total_ms += latency_ms;
        self.min_ms = self.min_ms.min(latency_ms);
        self.max_ms = self.max_ms.max(latency_ms);
        let sample = Reverse(LatencySample(latency_ms));
        if self.samples.len() < MAX_LATENCY_SAMPLES {
            self.samples.push(sample);
        } else if let Some(smallest_sample) = self.samples.peek() {
            if latency_ms > smallest_sample.0.value() {
                if let Some(mut smallest_sample) = self.samples.peek_mut() {
                    *smallest_sample = sample;
                }
            }
        }
    }

    fn snapshot(&self) -> LatencyHistogramSnapshot {
        if self.count == 0 {
            return LatencyHistogramSnapshot::default();
        }
        let mut samples = self
            .samples
            .iter()
            .map(|sample| sample.0.value())
            .collect::<Vec<_>>();
        samples.sort_by(f64::total_cmp);
        let sample_count = samples.len();
        let p50_ms = samples
            .get(sample_count / 2)
            .copied()
            .map(round2)
            .unwrap_or(0.0);
        let p99_index = sample_count
            .saturating_sub(1)
            .min((sample_count as f64 * 0.99) as usize);
        let p99_ms = samples.get(p99_index).copied().map(round2).unwrap_or(0.0);

        LatencyHistogramSnapshot {
            count: self.count,
            total_ms: round2(self.total_ms),
            min_ms: round2(self.min_ms),
            max_ms: round2(self.max_ms),
            avg_ms: round2(self.total_ms / self.count as f64),
            p50_ms,
            p99_ms,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LatencySample(f64);

impl LatencySample {
    fn value(self) -> f64 {
        self.0
    }
}

impl PartialEq for LatencySample {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for LatencySample {}

impl PartialOrd for LatencySample {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LatencySample {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Full stats snapshot.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StatsSnapshot {
    pub total_requests: u64,
    pub total_errors: u64,
    pub total_tokens: TokenTotals,
    pub models: BTreeMap<String, ModelStatsSnapshot>,
    pub tiers: BTreeMap<String, TierStatsSnapshot>,
    pub routing_overhead: LatencyHistogramSnapshot,
    pub cost_estimate: CostEstimate,
}

/// Aggregate token totals.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct TokenTotals {
    pub prompt: u64,
    pub completion: u64,
    pub cached: u64,
    pub cache_creation: u64,
    pub reasoning: u64,
    pub total: u64,
}

/// Per-model stats in a snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelStatsSnapshot {
    pub calls: u64,
    pub errors: u64,
    pub request_pct: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub token_pct: f64,
    pub cached_tokens: u64,
    pub cache_creation_tokens: u64,
    pub reasoning_tokens: u64,
    pub avg_prompt_tokens: f64,
    pub avg_completion_tokens: f64,
    pub cache_hit_rate: f64,
    pub model_call_latency: LatencyHistogramSnapshot,
    pub total_latency: LatencyHistogramSnapshot,
    pub tier: Option<String>,
}

/// Per-tier stats in a snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierStatsSnapshot {
    pub model: String,
    pub calls: u64,
    pub request_pct: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub token_pct: f64,
}

/// Latency histogram summary in milliseconds.
///
/// Non-finite latency samples are ignored and logged at debug level.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyHistogramSnapshot {
    pub count: u64,
    pub total_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub avg_ms: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
}

fn tier_snapshots(
    models: &BTreeMap<String, ModelStats>,
    model_order: &[String],
    total_tokens: u64,
    total_requests: u64,
) -> BTreeMap<String, TierStatsSnapshot> {
    let mut tiers = BTreeMap::new();
    for model in model_order {
        let Some(stats) = models.get(model) else {
            continue;
        };
        let Some(tier) = stats.tier.as_deref().filter(|tier| !tier.is_empty()) else {
            continue;
        };

        let entry = tiers
            .entry(tier.to_string())
            .or_insert_with(|| TierStatsSnapshot {
                model: model.clone(),
                calls: 0,
                request_pct: 0.0,
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                token_pct: 0.0,
            });
        entry.calls = entry.calls.saturating_add(stats.calls);
        entry.prompt_tokens = entry.prompt_tokens.saturating_add(stats.prompt_tokens);
        entry.completion_tokens = entry
            .completion_tokens
            .saturating_add(stats.completion_tokens);
    }

    for tier in tiers.values_mut() {
        tier.total_tokens = tier.prompt_tokens.saturating_add(tier.completion_tokens);
        tier.request_pct = if total_requests == 0 {
            0.0
        } else {
            round2(tier.calls as f64 / total_requests as f64 * 100.0)
        };
        tier.token_pct = if total_tokens == 0 {
            0.0
        } else {
            round2(tier.total_tokens as f64 / total_tokens as f64 * 100.0)
        };
    }
    tiers
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}
