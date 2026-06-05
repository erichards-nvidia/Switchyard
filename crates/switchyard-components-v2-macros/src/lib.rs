// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Attribute macros for concise components-v2 profile config structs.

use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, ItemStruct, LitStr};

/// Adds standard config derives, strict serde behavior, and a stable profile type.
#[allow(non_snake_case)]
#[proc_macro_attribute]
pub fn ProfileConfig(args: TokenStream, input: TokenStream) -> TokenStream {
    let kind = parse_macro_input!(args as LitStr);
    let input = parse_macro_input!(input as ItemStruct);
    emit_profile_config_struct(input, kind).into()
}

// Re-emits the struct with Switchyard's standard profile-config surface.
fn emit_profile_config_struct(input: ItemStruct, kind: LitStr) -> proc_macro2::TokenStream {
    let ident = input.ident.clone();
    quote! {
        #[derive(
            Clone,
            Debug,
            PartialEq,
            ::serde::Serialize,
            ::serde::Deserialize,
        )]
        #[serde(deny_unknown_fields)]
        #input

        impl #ident {
            /// Stable discriminator used when this profile appears in serialized config.
            pub const PROFILE_TYPE: &'static str = #kind;

            /// Returns the stable serialized discriminator for this profile config.
            pub fn profile_type(&self) -> &'static str {
                Self::PROFILE_TYPE
            }
        }
    }
}
