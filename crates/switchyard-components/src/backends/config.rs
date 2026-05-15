// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend config dispatch for built-in backend implementations.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use switchyard_core::{
    BackendFormat, BackendId, LlmBackend, LlmTarget, LlmTargetId, Result, SwitchyardError,
};

use super::{
    AnthropicNativeBackend, AnthropicNativeBackendConfig, LlmTargetBackend, MultiLlmBackendConfig,
    OpenAiNativeBackend, OpenAiNativeBackendConfig, StatsLlmBackendConfig,
};
use crate::config::{BuildResources, ComponentCatalog};

pub(crate) trait BackendConfigSpec {
    type Resolved;

    fn resolve(&self, context: &BackendConfigContext<'_>) -> Result<Self::Resolved>;

    fn build_resolved(
        &self,
        resolved: Self::Resolved,
        context: &BackendBuildContext<'_>,
        resources: &BuildResources,
    ) -> Result<Arc<dyn LlmBackend>>;

    fn validate(&self, context: &BackendConfigContext<'_>) -> Result<()> {
        self.resolve(context).map(|_| ())
    }

    fn referenced_backends(&self) -> Vec<&BackendId> {
        Vec::new()
    }

    fn accepted_targets(&self, context: &BackendConfigContext<'_>)
        -> Result<BTreeSet<LlmTargetId>>;

    fn build(
        &self,
        context: &BackendBuildContext<'_>,
        resources: &BuildResources,
    ) -> Result<Arc<dyn LlmBackend>> {
        let resolved = self.resolve(context.config_context())?;
        self.build_resolved(resolved, context, resources)
    }
}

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

            pub(crate) fn build(
                &self,
                backend_id: &BackendId,
                components: &ComponentCatalog,
                backends: &BTreeMap<BackendId, BackendConfig>,
                resources: &BuildResources,
            ) -> Result<Arc<dyn LlmBackend>> {
                let context = BackendBuildContext::root(components, backends, backend_id);
                self.build_in_context(&context, resources)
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
    };
}

macro_rules! define_native_backend_formats {
    ($($format:path => $backend:ty),+ $(,)?) => {
        fn validate_native_backend_format(target: &LlmTarget, owner: &str) -> Result<()> {
            match target.format {
                $($format => Ok(()),)+
                BackendFormat::Auto => Err(SwitchyardError::InvalidConfig(format!(
                    "{owner} target {} must have a resolved backend format",
                    target.id
                ))),
            }
        }

        fn build_native_backend_for_target(target: &LlmTarget) -> Result<Arc<dyn LlmBackend>> {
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

pub(crate) struct BackendConfigContext<'a> {
    components: &'a ComponentCatalog,
    backends: &'a BTreeMap<BackendId, BackendConfig>,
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
            backends,
            path: vec![backend_id.clone()],
        }
    }

    pub(crate) fn target(&self, target_id: &LlmTargetId) -> Result<&'a LlmTarget> {
        self.components.target(target_id)
    }

    pub(crate) fn resolve_target_with_format(
        &self,
        target_id: &LlmTargetId,
        expected: BackendFormat,
        backend_type: &str,
    ) -> Result<LlmTarget> {
        let target = self.target(target_id)?;
        if target.format == expected {
            return Ok(target.clone());
        }
        Err(SwitchyardError::InvalidConfig(format!(
            "{backend_type} backend target {} must have {expected:?} format, got {:?}",
            target.id, target.format
        )))
    }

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

    fn resolve_native_target(&self, owner: &str, target_id: &LlmTargetId) -> Result<LlmTarget> {
        let target = self.target(target_id)?;
        validate_native_backend_format(target, owner)?;
        Ok(target.clone())
    }

    pub(crate) fn validate_backend_ref(&self, owner: &str, backend_id: &BackendId) -> Result<()> {
        let backend = self.resolve_backend_ref(owner, backend_id)?;
        let context = self.child(backend_id);
        backend.validate_in_context(&context)
    }

    pub(crate) fn accepted_targets_for_backend_ref(
        &self,
        owner: &str,
        backend_id: &BackendId,
    ) -> Result<BTreeSet<LlmTargetId>> {
        let backend = self.resolve_backend_ref(owner, backend_id)?;
        let context = self.child(backend_id);
        backend.accepted_targets_in_context(&context)
    }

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

    fn child(&self, backend_id: &BackendId) -> Self {
        let mut path = self.path.clone();
        path.push(backend_id.clone());
        Self {
            components: self.components,
            backends: self.backends,
            path,
        }
    }
}

pub(crate) struct BackendBuildContext<'a> {
    config: BackendConfigContext<'a>,
}

impl<'a> BackendBuildContext<'a> {
    fn root(
        components: &'a ComponentCatalog,
        backends: &'a BTreeMap<BackendId, BackendConfig>,
        backend_id: &BackendId,
    ) -> Self {
        Self {
            config: BackendConfigContext::root(components, backends, backend_id),
        }
    }

    fn config_context(&self) -> &BackendConfigContext<'a> {
        &self.config
    }

    pub(crate) fn build_native_target_backend(
        &self,
        target: LlmTarget,
    ) -> Result<LlmTargetBackend> {
        let backend = build_native_backend_for_target(&target)?;
        Ok(LlmTargetBackend::new(target, backend))
    }

    pub(crate) fn build_backend_ref(
        &self,
        owner: &str,
        backend_id: &BackendId,
        resources: &BuildResources,
    ) -> Result<Arc<dyn LlmBackend>> {
        let backend = self.config.resolve_backend_ref(owner, backend_id)?;
        let context = BackendBuildContext {
            config: self.config.child(backend_id),
        };
        backend.build_in_context(&context, resources)
    }
}

define_backend_configs! {
    /// Built-in backend config variants.
    pub enum BackendConfig {
        "openai_native" => OpenAiNative(OpenAiNativeBackendConfig),
        "anthropic_native" => AnthropicNative(AnthropicNativeBackendConfig),
        "multi_llm" => MultiLlm(MultiLlmBackendConfig),
        "stats" => Stats(StatsLlmBackendConfig),
    }
}

define_native_backend_formats! {
    BackendFormat::OpenAi => OpenAiNativeBackend,
    BackendFormat::Anthropic => AnthropicNativeBackend,
}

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
