// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request processor config dispatch for built-in request processors.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use switchyard_core::{LlmTarget, LlmTargetId, RequestProcessor, Result};

use super::{RandomRoutingRequestProcessorConfig, StatsRequestProcessorConfig};
use crate::config::ComponentCatalog;

pub(crate) trait RequestProcessorConfigSpec {
    fn validate(&self, _components: &ComponentCatalog) -> Result<()> {
        Ok(())
    }

    fn selected_targets(&self) -> Vec<&LlmTargetId> {
        Vec::new()
    }

    fn build(
        &self,
        components: &ComponentCatalog,
        resolved_targets: &BTreeMap<LlmTargetId, LlmTarget>,
    ) -> Result<Arc<dyn RequestProcessor>>;
}

macro_rules! define_request_processor_configs {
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

            pub(crate) fn validate(&self, components: &ComponentCatalog) -> Result<()> {
                match self {
                    $(Self::$variant(config) => <$config as RequestProcessorConfigSpec>::validate(config, components),)+
                }
            }

            pub(crate) fn selected_targets(&self) -> Vec<&LlmTargetId> {
                match self {
                    $(Self::$variant(config) => <$config as RequestProcessorConfigSpec>::selected_targets(config),)+
                }
            }

            pub(crate) fn build(
                &self,
                components: &ComponentCatalog,
                resolved_targets: &BTreeMap<LlmTargetId, LlmTarget>,
            ) -> Result<Arc<dyn RequestProcessor>> {
                match self {
                    $(Self::$variant(config) => <$config as RequestProcessorConfigSpec>::build(config, components, resolved_targets),)+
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

define_request_processor_configs! {
    /// Built-in request processor config variants.
    pub enum RequestProcessorConfig {
        "random_routing" => RandomRouting(RandomRoutingRequestProcessorConfig),
        "stats" => Stats(StatsRequestProcessorConfig),
    }
}
