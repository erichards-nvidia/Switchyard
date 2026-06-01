// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend config dispatch for built-in backend implementations.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use switchyard_core::{
    BackendFormat, BackendId, LlmBackend, LlmTarget, LlmTargetId, Result, SwitchyardError,
};

use super::common::validate_timeout_secs;
use super::{
    AnthropicNativeBackend, AnthropicNativeBackendConfig, LatencyServiceBackendConfig,
    LlmTargetBackend, MultiLlmBackendConfig, OpenAiNativeBackend, OpenAiNativeBackendConfig,
    StatsLlmBackendConfig,
};
use crate::config::{BuildResources, ComponentCatalog};

/// Component-local backend config contract used by the generated backend enum.
pub(crate) trait BackendConfigSpec {
    /// Fully resolved config shape used at runtime build time.
    type Resolved;

    /// Resolves IDs and validates references without constructing runtime clients.
    fn resolve(&self, context: &BackendConfigContext<'_>) -> Result<Self::Resolved>;

    /// Builds the runtime backend from the already-resolved config.
    fn build_resolved(
        &self,
        resolved: Self::Resolved,
        context: &BackendBuildContext<'_>,
        resources: &BuildResources,
    ) -> Result<Arc<dyn LlmBackend>>;

    /// Validates the backend-specific invariants.
    fn validate(&self, context: &BackendConfigContext<'_>) -> Result<()> {
        self.resolve(context).map(|_| ())
    }

    /// Returns nested backend references used by wrapper backends.
    fn referenced_backends(&self) -> Vec<&BackendId> {
        Vec::new()
    }

    /// Returns every target this backend may legally serve.
    fn accepted_targets(&self, context: &BackendConfigContext<'_>)
        -> Result<BTreeSet<LlmTargetId>>;

    /// Resolves and builds the backend in one step for route construction.
    fn build(
        &self,
        context: &BackendBuildContext<'_>,
        resources: &BuildResources,
    ) -> Result<Arc<dyn LlmBackend>> {
        let resolved = self.resolve(context.config_context())?;
        self.build_resolved(resolved, context, resources)
    }
}

// Defines the tagged serde enum and forwards each operation to the matching
// backend-specific config implementation. New backend variants should be added
// once here instead of hand-writing dispatch in validation and build code.
macro_rules! define_backend_configs {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($tag:literal => $variant:ident($config:ty)),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        #[serde(tag = "type")]
        $vis enum $name {
            $(
                #[serde(rename = $tag)]
                $variant($config),
            )+
        }

        impl $name {
            pub fn component_type(&self) -> &'static str {
                match self {
                    $(Self::$variant(_) => $tag,)+
                }
            }

            pub(crate) fn validate(
                &self,
                backend_id: &BackendId,
                components: &ComponentCatalog,
                backends: &BTreeMap<BackendId, BackendConfig>,
            ) -> Result<()> {
                let context = BackendConfigContext::root(components, backends, backend_id);
                self.validate_in_context(&context)
            }

            pub(crate) fn validate_in_context(&self, context: &BackendConfigContext<'_>) -> Result<()> {
                match self {
                    $(Self::$variant(config) => <$config as BackendConfigSpec>::validate(config, context),)+
                }
            }

            pub(crate) fn build_in_context(
                &self,
                context: &BackendBuildContext<'_>,
                resources: &BuildResources,
            ) -> Result<Arc<dyn LlmBackend>> {
                match self {
                    $(Self::$variant(config) => <$config as BackendConfigSpec>::build(config, context, resources),)+
                }
            }

            pub(crate) fn referenced_backends(&self) -> Vec<&BackendId> {
                match self {
                    $(Self::$variant(config) => <$config as BackendConfigSpec>::referenced_backends(config),)+
                }
            }

            pub(crate) fn accepted_targets(
                &self,
                backend_id: &BackendId,
                components: &ComponentCatalog,
                backends: &BTreeMap<BackendId, BackendConfig>,
            ) -> Result<BTreeSet<LlmTargetId>> {
                let context = BackendConfigContext::root(components, backends, backend_id);
                self.accepted_targets_in_context(&context)
            }

            pub(crate) fn accepted_targets_in_context(
                &self,
                context: &BackendConfigContext<'_>,
            ) -> Result<BTreeSet<LlmTargetId>> {
                match self {
                    $(Self::$variant(config) => <$config as BackendConfigSpec>::accepted_targets(config, context),)+
                }
            }
        }

        $(
            impl From<$config> for $name {
                fn from(config: $config) -> Self {
                    Self::$variant(config)
                }
            }
        )+
    };
}

// Maps runtime target formats to their native backend constructors. `Auto`
// intentionally remains unsupported here until Python compatibility no longer
// needs that serde value.
macro_rules! define_native_backend_formats {
    ($($format:path => $backend:ty),+ $(,)?) => {
        pub(crate) fn validate_native_backend_for_target(target: &LlmTarget, owner: &str) -> Result<()> {
            match target.format {
                $($format => validate_timeout_secs(owner, target.endpoint.timeout_secs),)+
                BackendFormat::Auto => Err(SwitchyardError::InvalidConfig(format!(
                    "{owner} target {} must have a resolved backend format",
                    target.id
                ))),
            }
        }

        pub(crate) fn build_native_backend_for_target(
            target: &LlmTarget,
        ) -> Result<Arc<dyn LlmBackend>> {
            validate_native_backend_for_target(target, "native backend")?;
            match target.format {
                $($format => Ok(Arc::new(<$backend>::new(target.clone())?)),)+
                BackendFormat::Auto => Err(SwitchyardError::InvalidConfig(format!(
                    "target {} must have a resolved backend format",
                    target.id
                ))),
            }
        }
    };
}

/// Read-only backend config resolution context.
pub(crate) struct BackendConfigContext<'a> {
    /// Shared components referenced by backend configs.
    components: &'a ComponentCatalog,
    /// Targets resolved once for runtime build; validation leaves this empty.
    resolved_targets: Option<&'a BTreeMap<LlmTargetId, LlmTarget>>,
    /// Backend map used for nested wrapper references.
    backends: &'a BTreeMap<BackendId, BackendConfig>,
    /// Current backend stack used to detect reference cycles.
    path: Vec<BackendId>,
}

impl<'a> BackendConfigContext<'a> {
    fn root(
        components: &'a ComponentCatalog,
        backends: &'a BTreeMap<BackendId, BackendConfig>,
        backend_id: &BackendId,
    ) -> Self {
        Self {
            components,
            resolved_targets: None,
            backends,
            path: vec![backend_id.clone()],
        }
    }

    /// Resolves one target from the component catalog.
    pub(crate) fn target(&self, target_id: &LlmTargetId) -> Result<LlmTarget> {
        if let Some(targets) = self.resolved_targets {
            return targets.get(target_id).cloned().ok_or_else(|| {
                SwitchyardError::InvalidConfig(format!("target {target_id} is not configured"))
            });
        }
        self.components.resolved_target(target_id)
    }

    /// Resolves a target and enforces that it has the backend's expected format.
    pub(crate) fn resolve_target_with_format(
        &self,
        target_id: &LlmTargetId,
        expected: BackendFormat,
        backend_type: &str,
    ) -> Result<LlmTarget> {
        let target = self.target(target_id)?;
        if target.format == expected {
            validate_timeout_secs(backend_type, target.endpoint.timeout_secs)?;
            return Ok(target);
        }
        Err(SwitchyardError::InvalidConfig(format!(
            "{backend_type} backend target {} must have {expected:?} format, got {:?}",
            target.id, target.format
        )))
    }

    /// Resolves a non-empty target list and rejects repeated target IDs.
    pub(crate) fn resolve_unique_native_targets(
        &self,
        owner: &str,
        target_ids: &[LlmTargetId],
    ) -> Result<Vec<LlmTarget>> {
        validate_no_duplicate_target_refs(owner, target_ids)?;
        target_ids
            .iter()
            .map(|target_id| self.resolve_native_target(owner, target_id))
            .collect()
    }

    /// Resolves one target that can be served by a native backend.
    fn resolve_native_target(&self, owner: &str, target_id: &LlmTargetId) -> Result<LlmTarget> {
        let target = self.target(target_id)?;
        validate_native_backend_for_target(&target, owner)?;
        Ok(target)
    }

    /// Validates a nested backend reference using cycle-aware context.
    pub(crate) fn validate_backend_ref(&self, owner: &str, backend_id: &BackendId) -> Result<()> {
        let backend = self.resolve_backend_ref(owner, backend_id)?;
        let context = self.child(backend_id);
        backend.validate_in_context(&context)
    }

    /// Resolves accepted targets for a nested backend reference.
    pub(crate) fn accepted_targets_for_backend_ref(
        &self,
        owner: &str,
        backend_id: &BackendId,
    ) -> Result<BTreeSet<LlmTargetId>> {
        let backend = self.resolve_backend_ref(owner, backend_id)?;
        let context = self.child(backend_id);
        backend.accepted_targets_in_context(&context)
    }

    /// Resolves a nested backend reference and reports cycles with the full path.
    fn resolve_backend_ref(
        &self,
        owner: &str,
        backend_id: &BackendId,
    ) -> Result<&'a BackendConfig> {
        if self.path.contains(backend_id) {
            let mut path = self.path.iter().map(BackendId::as_str).collect::<Vec<_>>();
            path.push(backend_id.as_str());
            return Err(SwitchyardError::InvalidConfig(format!(
                "{owner} backend reference cycle: {}",
                path.join(" -> ")
            )));
        }
        self.backends.get(backend_id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!(
                "{owner} references unknown backend {backend_id}"
            ))
        })
    }

    /// Extends the reference path for a nested backend operation.
    fn child(&self, backend_id: &BackendId) -> Self {
        let mut path = self.path.clone();
        path.push(backend_id.clone());
        Self {
            components: self.components,
            resolved_targets: self.resolved_targets,
            backends: self.backends,
            path,
        }
    }
}

/// Per-config backend cache used to share runtime backends across routes.
#[derive(Default)]
pub(crate) struct BackendBuildCache {
    backends: RefCell<BTreeMap<BackendId, Arc<dyn LlmBackend>>>,
}

impl BackendBuildCache {
    /// Builds one backend ID once and returns shared handles for repeated references.
    pub(crate) fn build_backend(
        &self,
        backend_id: &BackendId,
        components: &ComponentCatalog,
        backends: &BTreeMap<BackendId, BackendConfig>,
        resolved_targets: &BTreeMap<LlmTargetId, LlmTarget>,
        resources: &BuildResources,
    ) -> Result<Arc<dyn LlmBackend>> {
        if let Some(backend) = self.backends.borrow().get(backend_id).cloned() {
            return Ok(backend);
        }

        let backend = backends.get(backend_id).ok_or_else(|| {
            SwitchyardError::InvalidConfig(format!("backend {backend_id} is not configured"))
        })?;
        let context =
            BackendBuildContext::root(components, backends, backend_id, resolved_targets, self);
        let built = backend.build_in_context(&context, resources)?;
        self.backends
            .borrow_mut()
            .insert(backend_id.clone(), built.clone());
        Ok(built)
    }
}

/// Backend build context with the same reference stack as validation.
pub(crate) struct BackendBuildContext<'a> {
    /// Read-only validation context reused during build.
    config: BackendConfigContext<'a>,
    /// Shared backend cache for the current config build.
    cache: &'a BackendBuildCache,
}

impl<'a> BackendBuildContext<'a> {
    fn root(
        components: &'a ComponentCatalog,
        backends: &'a BTreeMap<BackendId, BackendConfig>,
        backend_id: &BackendId,
        resolved_targets: &'a BTreeMap<LlmTargetId, LlmTarget>,
        cache: &'a BackendBuildCache,
    ) -> Self {
        Self {
            config: BackendConfigContext {
                components,
                resolved_targets: Some(resolved_targets),
                backends,
                path: vec![backend_id.clone()],
            },
            cache,
        }
    }

    fn config_context(&self) -> &BackendConfigContext<'a> {
        &self.config
    }

    /// Builds a native target backend while keeping the target visible for wrappers.
    pub(crate) fn build_native_target_backend(
        &self,
        target: LlmTarget,
    ) -> Result<LlmTargetBackend> {
        let backend = build_native_backend_for_target(&target)?;
        Ok(LlmTargetBackend::new(target, backend))
    }

    /// Builds a nested backend reference with cycle-aware context.
    pub(crate) fn build_backend_ref(
        &self,
        owner: &str,
        backend_id: &BackendId,
        resources: &BuildResources,
    ) -> Result<Arc<dyn LlmBackend>> {
        if let Some(backend) = self.cache.backends.borrow().get(backend_id).cloned() {
            return Ok(backend);
        }
        let backend = self.config.resolve_backend_ref(owner, backend_id)?;
        let context = BackendBuildContext {
            config: self.config.child(backend_id),
            cache: self.cache,
        };
        let built = backend.build_in_context(&context, resources)?;
        self.cache
            .backends
            .borrow_mut()
            .insert(backend_id.clone(), built.clone());
        Ok(built)
    }
}

define_backend_configs! {
    /// Built-in backend config variants.
    pub enum BackendConfig {
        "openai_native" => OpenAiNative(OpenAiNativeBackendConfig),
        "anthropic_native" => AnthropicNative(AnthropicNativeBackendConfig),
        "multi_llm" => MultiLlm(MultiLlmBackendConfig),
        "latency_service" => LatencyService(LatencyServiceBackendConfig),
        "stats" => Stats(StatsLlmBackendConfig),
    }
}

define_native_backend_formats! {
    BackendFormat::OpenAi => OpenAiNativeBackend,
    BackendFormat::Anthropic => AnthropicNativeBackend,
}

// Target lists are user-authored config, so duplicate references are rejected
// before they can make routing behavior ambiguous.
fn validate_no_duplicate_target_refs(owner: &str, refs: &[LlmTargetId]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for id in refs {
        if !seen.insert(id) {
            return Err(SwitchyardError::InvalidConfig(format!(
                "duplicate {owner} target reference {id}"
            )));
        }
    }
    Ok(())
}
