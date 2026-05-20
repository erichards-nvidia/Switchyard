// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Target selection policy for latency-service routing.

use std::collections::{BTreeMap, BTreeSet};

use rand::distributions::{Distribution, WeightedIndex};
use rand::Rng;
use switchyard_core::{LlmTargetId, Result, SwitchyardError};

use super::health::{EndpointHealth, EndpointHealthStatus};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SelectedEndpoint {
    // Target ID handed to MultiLlmBackend through `ProxyContext`.
    pub(crate) target_id: LlmTargetId,
    // Health snapshot captured at selection time for observability.
    pub(crate) health: EndpointHealth,
}

pub(crate) fn select_endpoint(
    snapshot: &BTreeMap<LlmTargetId, EndpointHealth>,
    excluded: &BTreeSet<LlmTargetId>,
) -> Result<SelectedEndpoint> {
    let candidates = candidates_by_tier(snapshot, excluded);
    // Tier ordering intentionally keeps unknown endpoints above degraded ones:
    // a missing poll should not permanently shadow a target behind a known-bad
    // endpoint.
    for tier in [
        EndpointHealthStatus::Healthy,
        EndpointHealthStatus::Unknown,
        EndpointHealthStatus::Degraded,
    ] {
        if let Some(entries) = candidates.get(&tier).filter(|entries| !entries.is_empty()) {
            return pick_from_tier(entries);
        }
    }

    Err(SwitchyardError::InvalidConfig(
        "latency_service backend has no selectable targets".to_string(),
    ))
}

fn candidates_by_tier(
    snapshot: &BTreeMap<LlmTargetId, EndpointHealth>,
    excluded: &BTreeSet<LlmTargetId>,
) -> BTreeMap<EndpointHealthStatus, Vec<(LlmTargetId, EndpointHealth)>> {
    let mut by_tier = BTreeMap::from([
        (EndpointHealthStatus::Healthy, Vec::new()),
        (EndpointHealthStatus::Unknown, Vec::new()),
        (EndpointHealthStatus::Degraded, Vec::new()),
    ]);
    for (target_id, health) in snapshot {
        if excluded.contains(target_id) {
            continue;
        }
        by_tier
            .entry(health.status)
            .or_default()
            .push((target_id.clone(), *health));
    }
    by_tier
}

fn pick_from_tier(entries: &[(LlmTargetId, EndpointHealth)]) -> Result<SelectedEndpoint> {
    if entries.len() == 1 {
        let (target_id, health) = entries[0].clone();
        return Ok(SelectedEndpoint { target_id, health });
    }

    let latencies = entries
        .iter()
        .map(|(_, health)| health.last_latency_ms)
        .collect::<Vec<_>>();
    let all_latencies_usable = latencies
        .iter()
        .all(|latency| latency.is_some_and(|value| value.is_finite() && value > 0.0));

    let index = if all_latencies_usable {
        // Lower latency should receive more traffic, but not all traffic. Using
        // inverse-latency weights keeps the policy smooth as measurements drift.
        let weights = latencies
            .iter()
            .map(|latency| {
                latency
                    .map(|value| 1.0 / value)
                    .ok_or_else(|| SwitchyardError::Other("latency missing".to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        weighted_index(&weights)?
    } else {
        // Partial or invalid latency data should not bias routing based on
        // whichever endpoints happened to report first.
        rand::thread_rng().gen_range(0..entries.len())
    };

    let (target_id, health) = entries
        .get(index)
        .cloned()
        .ok_or_else(|| SwitchyardError::Other("selected latency index was invalid".to_string()))?;
    Ok(SelectedEndpoint { target_id, health })
}

fn weighted_index(weights: &[f64]) -> Result<usize> {
    let distribution = WeightedIndex::new(weights).map_err(|error| {
        SwitchyardError::InvalidConfig(format!(
            "latency_service computed invalid target weights: {error}"
        ))
    })?;
    Ok(distribution.sample(&mut rand::thread_rng()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(value: &'static str) -> LlmTargetId {
        LlmTargetId::from_static(value)
    }

    fn snapshot(
        entries: impl IntoIterator<Item = (&'static str, EndpointHealth)>,
    ) -> BTreeMap<LlmTargetId, EndpointHealth> {
        entries
            .into_iter()
            .map(|(target_id, health)| (id(target_id), health))
            .collect()
    }

    #[test]
    fn healthy_is_preferred_over_unknown_and_degraded() -> Result<()> {
        let snapshot = snapshot([
            (
                "unknown",
                EndpointHealth::new(EndpointHealthStatus::Unknown),
            ),
            (
                "degraded",
                EndpointHealth::new(EndpointHealthStatus::Degraded),
            ),
            (
                "healthy",
                EndpointHealth::new(EndpointHealthStatus::Healthy),
            ),
        ]);

        for _ in 0..50 {
            let selected = select_endpoint(&snapshot, &BTreeSet::new())?;
            assert_eq!(selected.target_id, id("healthy"));
        }
        Ok(())
    }

    #[test]
    fn unknown_is_preferred_over_degraded() -> Result<()> {
        let snapshot = snapshot([
            (
                "degraded",
                EndpointHealth::new(EndpointHealthStatus::Degraded),
            ),
            (
                "unknown",
                EndpointHealth::new(EndpointHealthStatus::Unknown),
            ),
        ]);

        for _ in 0..50 {
            let selected = select_endpoint(&snapshot, &BTreeSet::new())?;
            assert_eq!(selected.target_id, id("unknown"));
        }
        Ok(())
    }

    #[test]
    fn faster_endpoint_gets_more_traffic_within_same_tier() -> Result<()> {
        let snapshot = snapshot([
            (
                "fast",
                EndpointHealth::with_latency(EndpointHealthStatus::Healthy, 50.0),
            ),
            (
                "slow",
                EndpointHealth::with_latency(EndpointHealthStatus::Healthy, 500.0),
            ),
        ]);

        let mut fast = 0;
        let mut slow = 0;
        for _ in 0..2_000 {
            match select_endpoint(&snapshot, &BTreeSet::new())?
                .target_id
                .as_str()
            {
                "fast" => fast += 1,
                "slow" => slow += 1,
                other => {
                    return Err(SwitchyardError::Other(format!(
                        "unexpected target selected: {other}"
                    )))
                }
            }
        }

        assert!(
            fast > slow * 5,
            "expected fast endpoint to dominate inverse-latency routing; fast={fast}, slow={slow}"
        );
        Ok(())
    }

    #[test]
    fn missing_latency_falls_back_to_uniform_random() -> Result<()> {
        let snapshot = snapshot([
            (
                "with-latency",
                EndpointHealth::with_latency(EndpointHealthStatus::Healthy, 50.0),
            ),
            (
                "without-latency",
                EndpointHealth::new(EndpointHealthStatus::Healthy),
            ),
        ]);

        let mut first = 0;
        let mut second = 0;
        for _ in 0..2_000 {
            match select_endpoint(&snapshot, &BTreeSet::new())?
                .target_id
                .as_str()
            {
                "with-latency" => first += 1,
                "without-latency" => second += 1,
                other => {
                    return Err(SwitchyardError::Other(format!(
                        "unexpected target selected: {other}"
                    )))
                }
            }
        }

        assert!(
            (850..=1150).contains(&first),
            "uniform fallback should stay near 50/50; first={first}, second={second}"
        );
        assert!(
            (850..=1150).contains(&second),
            "uniform fallback should stay near 50/50; first={first}, second={second}"
        );
        Ok(())
    }

    #[test]
    fn non_positive_latency_falls_back_without_dividing_by_zero() -> Result<()> {
        let snapshot = snapshot([
            (
                "zero",
                EndpointHealth::with_latency(EndpointHealthStatus::Healthy, 0.0),
            ),
            (
                "positive",
                EndpointHealth::with_latency(EndpointHealthStatus::Healthy, 100.0),
            ),
        ]);

        for _ in 0..100 {
            let selected = select_endpoint(&snapshot, &BTreeSet::new())?;
            assert!(selected.target_id == id("zero") || selected.target_id == id("positive"));
        }
        Ok(())
    }

    #[test]
    fn excluded_targets_are_not_selected_when_alternatives_exist() -> Result<()> {
        let snapshot = snapshot([
            ("first", EndpointHealth::new(EndpointHealthStatus::Healthy)),
            ("second", EndpointHealth::new(EndpointHealthStatus::Healthy)),
        ]);
        let excluded = BTreeSet::from([id("first")]);

        for _ in 0..50 {
            let selected = select_endpoint(&snapshot, &excluded)?;
            assert_eq!(selected.target_id, id("second"));
        }
        Ok(())
    }
}
