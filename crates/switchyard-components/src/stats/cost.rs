// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Best-effort token cost estimation for stats snapshots.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::accumulator::ModelStatsSnapshot;

/// Cost estimate for all recorded models.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CostEstimate {
    pub models: BTreeMap<String, CostBreakdown>,
    pub total_cost: f64,
}

/// Per-model cost breakdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CostBreakdown {
    pub base_input_cost: f64,
    pub cached_input_cost: f64,
    pub cache_write_cost: f64,
    pub input_cost: f64,
    pub output_cost: f64,
    pub total_cost: f64,
}

#[derive(Clone, Copy, Debug)]
struct ModelPrice {
    input: f64,
    output: f64,
    cached: f64,
    cache_write: f64,
}

/// Estimates token cost from per-model stats.
pub fn estimate_cost(models: &BTreeMap<String, ModelStatsSnapshot>) -> CostEstimate {
    let mut estimated = BTreeMap::new();
    let mut total_cost = 0.0;

    for (model, stats) in models {
        let breakdown = estimate_model_cost(
            model,
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.cached_tokens,
            stats.cache_creation_tokens,
        );
        total_cost += breakdown.total_cost;
        estimated.insert(model.clone(), breakdown);
    }

    CostEstimate {
        models: estimated,
        total_cost: round6(total_cost),
    }
}

pub fn estimate_model_cost(
    model: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    cache_creation_tokens: u64,
) -> CostBreakdown {
    let prices = raw_model_price(model).unwrap_or(ModelPrice {
        input: 0.0,
        output: 0.0,
        cached: 0.0,
        cache_write: 0.0,
    });
    let base_input = prompt_tokens
        .saturating_sub(cached_tokens)
        .saturating_sub(cache_creation_tokens);
    let base_input_cost = base_input as f64 / 1e6 * prices.input;
    let cached_input_cost = cached_tokens as f64 / 1e6 * prices.cached;
    let cache_write_cost = cache_creation_tokens as f64 / 1e6 * prices.cache_write;
    let input_cost = base_input_cost + cached_input_cost + cache_write_cost;
    let output_cost = completion_tokens as f64 / 1e6 * prices.output;
    CostBreakdown {
        base_input_cost: round6(base_input_cost),
        cached_input_cost: round6(cached_input_cost),
        cache_write_cost: round6(cache_write_cost),
        input_cost: round6(input_cost),
        output_cost: round6(output_cost),
        total_cost: round6(input_cost + output_cost),
    }
}

pub fn has_model_price(model: &str) -> bool {
    raw_model_price(model).is_some()
}

fn raw_model_price(model: &str) -> Option<ModelPrice> {
    let price = match model {
        "openai/openai/gpt-5.2" | "openai/openai/openai/gpt-5.2" => ModelPrice {
            input: 1.75,
            output: 14.00,
            cached: 0.175,
            cache_write: 1.75,
        },
        "nvidia/nvidia/nemotron-3-super-v3" | "openai/nvidia/nvidia/nemotron-3-super-v3" => {
            ModelPrice {
                input: 0.10,
                output: 0.50,
                cached: 0.01,
                cache_write: 0.10,
            }
        }
        "aws/anthropic/bedrock-claude-opus-4-7"
        | "aws/anthropic/bedrock-claude-opus-4-6"
        | "aws/anthropic/bedrock-claude-opus-4-5"
        | "azure/anthropic/claude-opus-4-6"
        | "claude-opus-4-7"
        | "claude-opus-4-6"
        | "claude-opus-4-5" => ModelPrice {
            input: 5.00,
            output: 25.00,
            cached: 0.50,
            cache_write: 6.25,
        },
        "aws/anthropic/bedrock-claude-sonnet-4-6"
        | "aws/anthropic/bedrock-claude-sonnet-4-5"
        | "claude-sonnet-4-6"
        | "claude-sonnet-4-5" => ModelPrice {
            input: 3.00,
            output: 15.00,
            cached: 0.30,
            cache_write: 3.75,
        },
        "aws/anthropic/bedrock-claude-haiku-4-5" | "claude-haiku-4-5" => ModelPrice {
            input: 1.00,
            output: 5.00,
            cached: 0.10,
            cache_write: 1.25,
        },
        _ => return None,
    };
    Some(price)
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}
