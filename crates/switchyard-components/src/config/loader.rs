// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config file parsing and environment interpolation.
//!
//! This module is deliberately independent from the Rust HTTP server so the
//! same loader can be exposed through PyO3 bindings and reused by non-server
//! hosts.

use std::env;
use std::fs;
use std::path::Path;

use switchyard_core::{Result, SwitchyardError};

use super::SwitchyardConfig;

/// Supported serialized config formats.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConfigFormat {
    /// Infer format from the config file extension.
    Auto,
    /// Decode config as JSON.
    Json,
    /// Decode config as TOML.
    Toml,
    /// Decode config as YAML.
    Yaml,
}

impl ConfigFormat {
    /// Resolves `Auto` using the provided path extension.
    pub fn resolve_path(self, path: &Path) -> Result<Self> {
        if self != Self::Auto {
            return Ok(self);
        }

        match path.extension().and_then(|extension| extension.to_str()) {
            Some("json") => Ok(Self::Json),
            Some("toml") => Ok(Self::Toml),
            Some("yaml" | "yml") => Ok(Self::Yaml),
            Some(extension) => Err(SwitchyardError::InvalidConfig(format!(
                "cannot infer config format from extension {extension:?}; pass --config-format"
            ))),
            None => Err(SwitchyardError::InvalidConfig(
                "cannot infer config format without a file extension; pass --config-format"
                    .to_string(),
            )),
        }
    }
}

/// Reads, interpolates, and decodes a config file.
pub fn load_switchyard_config(path: &Path, format: ConfigFormat) -> Result<SwitchyardConfig> {
    let raw = fs::read_to_string(path).map_err(|error| {
        SwitchyardError::InvalidConfig(format!(
            "failed to read config file {}: {error}",
            path.display()
        ))
    })?;
    parse_switchyard_config(&raw, format.resolve_path(path)?)
}

/// Parses config using the real process environment for interpolation.
pub fn parse_switchyard_config(raw: &str, format: ConfigFormat) -> Result<SwitchyardConfig> {
    let env_lookup = |name: &str| env::var(name);
    parse_switchyard_config_with_env(raw, format, &env_lookup)
}

/// Parses config with an injectable environment lookup for deterministic hosts and tests.
pub fn parse_switchyard_config_with_env(
    raw: &str,
    format: ConfigFormat,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<SwitchyardConfig> {
    match format {
        ConfigFormat::Json => parse_json_config(raw, env_lookup),
        ConfigFormat::Toml => parse_toml_config(raw, env_lookup),
        ConfigFormat::Yaml => parse_yaml_config(raw, env_lookup),
        ConfigFormat::Auto => Err(SwitchyardError::InvalidConfig(
            "config format must be resolved before parsing".to_string(),
        )),
    }
}

/// Parses JSON config after applying recursive environment interpolation.
fn parse_json_config(
    raw: &str,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<SwitchyardConfig> {
    let mut value = serde_json::from_str::<serde_json::Value>(raw).map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to parse JSON config: {error}"))
    })?;
    interpolate_json_env(&mut value, env_lookup)?;
    serde_json::from_value(value).map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to decode JSON config: {error}"))
    })
}

/// Parses TOML config after applying recursive environment interpolation.
fn parse_toml_config(
    raw: &str,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<SwitchyardConfig> {
    let mut value = toml::from_str::<toml::Value>(raw).map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to parse TOML config: {error}"))
    })?;
    interpolate_toml_env(&mut value, env_lookup)?;
    value.try_into().map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to decode TOML config: {error}"))
    })
}

/// Parses YAML config after applying recursive environment interpolation.
fn parse_yaml_config(
    raw: &str,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<SwitchyardConfig> {
    let mut value = yaml_serde::from_str::<yaml_serde::Value>(raw).map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to parse YAML config: {error}"))
    })?;
    interpolate_yaml_env(&mut value, env_lookup)?;
    yaml_serde::from_value(value).map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to decode YAML config: {error}"))
    })
}

/// Recursively replaces `${VAR}` placeholders in JSON string values.
fn interpolate_json_env(
    value: &mut serde_json::Value,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<()> {
    match value {
        serde_json::Value::String(text) => interpolate_env_string_in_place(text, env_lookup),
        serde_json::Value::Array(values) => values
            .iter_mut()
            .try_for_each(|value| interpolate_json_env(value, env_lookup)),
        serde_json::Value::Object(values) => values
            .values_mut()
            .try_for_each(|value| interpolate_json_env(value, env_lookup)),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            Ok(())
        }
    }
}

/// Recursively replaces `${VAR}` placeholders in TOML string values.
fn interpolate_toml_env(
    value: &mut toml::Value,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<()> {
    match value {
        toml::Value::String(text) => interpolate_env_string_in_place(text, env_lookup),
        toml::Value::Array(values) => values
            .iter_mut()
            .try_for_each(|value| interpolate_toml_env(value, env_lookup)),
        toml::Value::Table(values) => values
            .iter_mut()
            .try_for_each(|(_, value)| interpolate_toml_env(value, env_lookup)),
        toml::Value::Integer(_)
        | toml::Value::Float(_)
        | toml::Value::Boolean(_)
        | toml::Value::Datetime(_) => Ok(()),
    }
}

/// Recursively replaces `${VAR}` placeholders in YAML string values.
fn interpolate_yaml_env(
    value: &mut yaml_serde::Value,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<()> {
    match value {
        yaml_serde::Value::String(text) => interpolate_env_string_in_place(text, env_lookup),
        yaml_serde::Value::Sequence(values) => values
            .iter_mut()
            .try_for_each(|value| interpolate_yaml_env(value, env_lookup)),
        yaml_serde::Value::Mapping(values) => values
            .iter_mut()
            .try_for_each(|(_, value)| interpolate_yaml_env(value, env_lookup)),
        yaml_serde::Value::Tagged(tagged) => interpolate_yaml_env(&mut tagged.value, env_lookup),
        yaml_serde::Value::Null | yaml_serde::Value::Bool(_) | yaml_serde::Value::Number(_) => {
            Ok(())
        }
    }
}

/// Replaces placeholders inside one mutable string value.
fn interpolate_env_string_in_place(
    text: &mut String,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<()> {
    *text = interpolate_env_string(text, env_lookup)?;
    Ok(())
}

/// Expands every `${VAR}` placeholder in one string.
fn interpolate_env_string(
    input: &str,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<String> {
    let mut output = String::new();
    let mut remaining = input;

    while let Some(start) = remaining.find("${") {
        output.push_str(&remaining[..start]);
        let after_start = &remaining[start + 2..];
        let Some(end) = after_start.find('}') else {
            return Err(SwitchyardError::InvalidConfig(format!(
                "unterminated environment placeholder in {input:?}"
            )));
        };
        let name = &after_start[..end];
        validate_env_name(name)?;
        // Keep interpolation string-only so serde format types remain owned by
        // serde and config structs rather than by ad hoc string parsing.
        let value = env_lookup(name).map_err(|error| {
            SwitchyardError::InvalidConfig(format!(
                "failed to resolve environment placeholder ${{{name}}}: {error}"
            ))
        })?;
        if value.trim().is_empty() {
            return Err(SwitchyardError::InvalidConfig(format!(
                "environment variable {name} is empty"
            )));
        }
        output.push_str(&value);
        remaining = &after_start[end + 1..];
    }

    output.push_str(remaining);
    Ok(output)
}

/// Restricts placeholder names to shell-style environment identifiers.
fn validate_env_name(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(SwitchyardError::InvalidConfig(
            "environment placeholder name must not be empty".to_string(),
        ));
    };
    if !(first == '_' || first.is_ascii_alphabetic()) {
        return Err(SwitchyardError::InvalidConfig(format!(
            "invalid environment placeholder name {name:?}"
        )));
    }
    if chars.any(|ch| !(ch == '_' || ch.is_ascii_alphanumeric())) {
        return Err(SwitchyardError::InvalidConfig(format!(
            "invalid environment placeholder name {name:?}"
        )));
    }
    Ok(())
}
