// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Small validation helpers shared by central config types.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use switchyard_core::{Result, SwitchyardError};

/// Rejects duplicate references while preserving stable diagnostic wording.
pub(super) fn validate_no_duplicate_refs<T>(kind: &str, refs: &[T]) -> Result<()>
where
    T: Ord + fmt::Display,
{
    let mut seen = BTreeSet::new();
    for id in refs {
        if !seen.insert(id) {
            return Err(SwitchyardError::InvalidConfig(format!(
                "duplicate {kind} reference {id}"
            )));
        }
    }
    Ok(())
}

/// Rejects configured components that are absent from one ordered pipeline.
pub(super) fn reject_unused_components<K, C>(
    kind: &str,
    configured: &BTreeMap<K, C>,
    ordered: &[K],
    owner: &str,
) -> Result<()>
where
    K: Ord + fmt::Display,
{
    let ordered = ordered.iter().collect::<BTreeSet<_>>();
    for id in configured.keys() {
        if !ordered.contains(id) {
            return Err(SwitchyardError::InvalidConfig(format!(
                "{kind} {id} is configured but not referenced by the {owner}"
            )));
        }
    }
    Ok(())
}

/// Rejects configured components that are absent from a precomputed reference set.
pub(super) fn reject_unused_components_in_set<K, C>(
    kind: &str,
    configured: &BTreeMap<K, C>,
    referenced: &BTreeSet<&K>,
    owner: &str,
) -> Result<()>
where
    K: Ord + fmt::Display,
{
    for id in configured.keys() {
        if !referenced.contains(id) {
            return Err(SwitchyardError::InvalidConfig(format!(
                "{kind} {id} is configured but not referenced by the {owner}"
            )));
        }
    }
    Ok(())
}
