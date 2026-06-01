// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Macros that keep profile definitions close to their generated config glue.

/// Defines a reusable field group for one or more profile configs.
#[macro_export]
macro_rules! define_profile_fields {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                $field_vis:vis $field:ident : $ty:ty
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq, ::serde::Serialize, ::serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        $vis struct $name {
            $(
                $(#[$field_meta])*
                $field_vis $field: $ty,
            )*
        }
    };
}

/// Defines a profile config struct and its graph-lowering implementation.
#[macro_export]
macro_rules! define_profile {
    (
        $(#[$meta:meta])*
        $vis:vis profile $name:ident as $profile_type:literal {
            fields {
                $(
                    $(#[$field_meta:meta])*
                    $field_vis:vis $field:ident : $ty:ty
                ),* $(,)?
            }

            pipeline |$pipeline_profile:ident, $pipeline_context:ident, $pipeline:ident| $pipeline_block:block
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq, ::serde::Serialize, ::serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        $vis struct $name {
            $(
                $(#[$field_meta])*
                $field_vis $field: $ty,
            )*
        }

        impl $name {
            /// Stable discriminator used when the profile appears in serialized config.
            pub const PROFILE_TYPE: &'static str = $profile_type;

            /// Returns the stable serialized discriminator for this profile config.
            pub fn profile_type(&self) -> &'static str {
                Self::PROFILE_TYPE
            }
        }

        impl $crate::ProfileConfigSpec for $name {
            fn compile_graph(
                &self,
                context: &$crate::ProfileContext<'_>,
            ) -> ::switchyard_core::Result<$crate::GraphConfig> {
                let $pipeline_profile = self;
                let $pipeline_context = context;
                let mut $pipeline =
                    $crate::__private::ProfilePipelineBuilder::new(context.profile_id());
                let result: ::switchyard_core::Result<()> = $pipeline_block;
                result?;
                Ok($pipeline.finish())
            }
        }
    };
}

/// Defines a tagged enum that dispatches validation and expansion to profile configs.
#[macro_export]
macro_rules! define_profile_configs {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $(
                $profile_type:literal => $variant:ident($config:ty)
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq, ::serde::Serialize, ::serde::Deserialize)]
        #[serde(tag = "type")]
        $vis enum $name {
            $(
                #[serde(rename = $profile_type)]
                $variant($config),
            )*
        }

        impl $name {
            /// Returns the stable serialized discriminator for the selected variant.
            pub fn profile_type(&self) -> &'static str {
                match self {
                    $(
                        Self::$variant(_) => $profile_type,
                    )*
                }
            }

            /// Validates the selected profile using the shared config context.
            pub fn validate(
                &self,
                context: &$crate::ProfileContext<'_>,
            ) -> ::switchyard_core::Result<()> {
                match self {
                    $(
                        Self::$variant(config) => {
                            <$config as $crate::ProfileConfigSpec>::validate(config, context)
                        }
                    )*
                }
            }

            /// Expands the selected profile into a graph config.
            pub fn build_graph(
                &self,
                context: &$crate::ProfileContext<'_>,
            ) -> ::switchyard_core::Result<$crate::GraphConfig> {
                match self {
                    $(
                        Self::$variant(config) => {
                            <$config as $crate::ProfileConfigSpec>::build_graph(config, context)
                        }
                    )*
                }
            }

            /// Compiles the selected profile into an unvalidated graph fragment.
            pub fn compile_graph(
                &self,
                context: &$crate::ProfileContext<'_>,
            ) -> ::switchyard_core::Result<$crate::GraphConfig> {
                match self {
                    $(
                        Self::$variant(config) => {
                            <$config as $crate::ProfileConfigSpec>::compile_graph(config, context)
                        }
                    )*
                }
            }
        }

    };
}
