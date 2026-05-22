// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config types and scored-signal records for the dimension collector.
//!
//! Port of `switchyard.experimental.rules_routing.config` (deleted in
//! e5f88be2). Mirrors `ClawRouter/src/router/types.ts` (MIT).
//! Only the fields the collector itself consumes are reproduced here;
//! the broader `RoutingConfig` (tier maps, promotions, model pricing)
//! lives with the eventual rules estimator (SWITCH-484), not the
//! context-signal layer.

use serde::{Deserialize, Serialize};

/// One scorer's output: dimension name, signed score, optional human-readable signal.
///
/// Scores roughly in `[-1, 1]`. Individual scorers narrow that range
/// (`simple_indicators` is non-positive, `code_presence` is non-negative).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DimensionScore {
    pub name: &'static str,
    pub score: f32,
    pub signal: Option<String>,
}

impl DimensionScore {
    /// Convenience constructor for the no-signal case (score 0.0).
    pub fn zero(name: &'static str) -> Self {
        Self {
            name,
            score: 0.0,
            signal: None,
        }
    }
}

/// Token-count thresholds for `score_token_count`.
///
/// Below `short` → score `-1.0` (looks SIMPLE). Above `long` → score
/// `+1.0` (looks COMPLEX). In-between → `0.0`. Defaults match
/// `ScoringConfig` in the deleted Python.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenCountThresholds {
    pub short: u32,
    pub long: u32,
}

impl Default for TokenCountThresholds {
    fn default() -> Self {
        Self {
            short: 50,
            long: 500,
        }
    }
}

/// Pre-lowercased keyword list for substring-match scorers.
///
/// Keyword lists are lowercased once at config construction so the
/// per-request hot path does only the prompt-side `to_lowercase()` plus
/// `O(len(keywords) × len(text))` substring scans. Mirrors the
/// `_lowercase_once` precondition of the Python scorers.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Keywords(Vec<String>);

impl Keywords {
    /// Constructs a lowercased keyword set from any iterator of strings.
    pub fn new(items: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        let lowered: Vec<String> = items
            .into_iter()
            .map(|item| item.as_ref().to_lowercase())
            .collect();
        Self(lowered)
    }

    /// Returns the underlying lowercased keyword slice.
    pub fn as_slice(&self) -> &[String] {
        &self.0
    }

    /// Returns whether the keyword set is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Per-scorer configuration consumed by the dimension collector.
///
/// Only the subset of `ScoringConfig` the collector needs lives here.
/// Tier boundaries, dimension weights, confidence calibration, and
/// model-pricing knobs belong to the future rules estimator
/// (SWITCH-484) — putting them here would couple the context-signal
/// layer to scoring policy.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScoringConfig {
    pub token_count: TokenCountThresholds,
    pub code_keywords: Keywords,
    pub reasoning_keywords: Keywords,
    pub simple_keywords: Keywords,
    pub technical_keywords: Keywords,
    pub creative_keywords: Keywords,
    pub imperative_verbs: Keywords,
    pub constraint_indicators: Keywords,
    pub output_format_keywords: Keywords,
    pub reference_keywords: Keywords,
    pub negation_keywords: Keywords,
    pub domain_specific_keywords: Keywords,
    pub agentic_task_keywords: Keywords,
}
