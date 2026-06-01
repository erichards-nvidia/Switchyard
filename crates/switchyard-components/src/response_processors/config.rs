// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response processor config dispatch for built-in response processors.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use switchyard_core::{ResponseProcessor, Result};

use super::StatsResponseProcessorConfig;
use crate::config::{BuildResources, ComponentCatalog};

pub(crate) trait ResponseProcessorConfigSpec {
    fn validate(&self, _components: &ComponentCatalog) -> Result<()> {
        Ok(())
    }

    fn build(
        &self,
        components: &ComponentCatalog,
        resources: &BuildResources,
    ) -> Result<Arc<dyn ResponseProcessor>>;
}

macro_rules! define_response_processor_configs {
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
                    $(Self::$variant(config) => <$config as ResponseProcessorConfigSpec>::validate(config, components),)+
                }
            }

            pub(crate) fn build(
                &self,
                components: &ComponentCatalog,
                resources: &BuildResources,
            ) -> Result<Arc<dyn ResponseProcessor>> {
                match self {
                    $(Self::$variant(config) => <$config as ResponseProcessorConfigSpec>::build(config, components, resources),)+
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

define_response_processor_configs! {
    /// Built-in response processor config variants.
    pub enum ResponseProcessorConfig {
        "stats" => Stats(StatsResponseProcessorConfig),
    }
}
