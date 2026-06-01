// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for reusable config parsing and environment interpolation.

mod support;

use std::fs;
use std::path::Path;

use switchyard_components::{ConfigFormat, SwitchyardConfig};
use switchyard_core::SwitchyardError;

use support::config::TestResult;

// Keeps auto-detection strict so unsupported formats fail with guidance.
#[test]
fn rejects_unknown_config_extension_in_auto_mode() -> TestResult {
    let error = match ConfigFormat::Auto.resolve_path(Path::new("switchyard.conf")) {
        Ok(_) => {
            return Err(SwitchyardError::Other(
                "unknown extension should fail auto-detection".to_string(),
            )
            .into());
        }
        Err(error) => error,
    };

    assert!(error.to_string().contains("pass --config-format"));
    Ok(())
}

// YAML is a first-class user config format, and both common extensions work.
#[test]
fn auto_detects_yaml_extensions() -> TestResult {
    assert_eq!(
        ConfigFormat::Auto.resolve_path(Path::new("switchyard.yaml"))?,
        ConfigFormat::Yaml
    );
    assert_eq!(
        ConfigFormat::Auto.resolve_path(Path::new("switchyard.yml"))?,
        ConfigFormat::Yaml
    );
    Ok(())
}

// File loading should infer TOML from the extension and return the Rust config object.
#[test]
fn loads_config_from_path_with_auto_format() -> TestResult {
    let path = std::env::temp_dir().join(format!(
        "switchyard-config-loader-{}-{}.toml",
        std::process::id(),
        line!()
    ));
    fs::write(
        &path,
        r#"
            [targets.primary]
            model = "primary-model"
            format = "openai"
            base_url = "https://example.test/v1"
            api_key = "test-key"

            [profiles.primary-profile]
            type = "passthrough"
            target = "primary"
        "#,
    )?;

    let config = SwitchyardConfig::from_path(&path, ConfigFormat::Auto);
    let cleanup = fs::remove_file(&path);
    let config = config?;
    cleanup?;

    assert_eq!(config.profiles.len(), 1);
    assert!(!config.build()?.stats_enabled());
    Ok(())
}

// File loading should infer YAML from the extension and return the Rust config object.
#[test]
fn loads_yaml_config_from_path_with_auto_format() -> TestResult {
    let path = std::env::temp_dir().join(format!(
        "switchyard-config-loader-{}-{}.yaml",
        std::process::id(),
        line!()
    ));
    fs::write(
        &path,
        r#"
            targets:
              primary:
                model: primary-model
                format: openai
                base_url: https://example.test/v1
                api_key: test-key

            profiles:
              primary-profile:
                type: passthrough
                target: primary
        "#,
    )?;

    let config = SwitchyardConfig::from_path(&path, ConfigFormat::Auto);
    let cleanup = fs::remove_file(&path);
    let config = config?;
    cleanup?;

    assert_eq!(config.profiles.len(), 1);
    assert!(!config.build()?.stats_enabled());
    Ok(())
}

// Covers the smallest valid TOML config that builds a route table.
#[test]
fn parses_toml_switchyard_config() -> TestResult {
    let config = SwitchyardConfig::from_str(
        r#"
            [targets.primary]
            model = "primary-model"
            format = "openai"
            base_url = "https://example.test/v1"
            api_key = "test-key"
            timeout_secs = 5.0

            [profiles.primary-profile]
            type = "passthrough"
            target = "primary"
        "#,
        ConfigFormat::Toml,
    )?;

    assert_eq!(config.profiles.len(), 1);
    assert!(config
        .targets
        .contains_key(&switchyard_core::LlmTargetId::from_static("primary")));
    assert!(!config.build()?.stats_enabled());
    Ok(())
}

// The same profile-facing config shape should decode from JSON, TOML, and YAML.
#[test]
fn parses_json_toml_and_yaml_with_equivalent_results() -> TestResult {
    let toml_config = SwitchyardConfig::from_str(
        r#"
            [targets.primary]
            model = "primary-model"
            format = "openai"
            base_url = "https://example.test/v1"
            api_key = "test-key"

            [profiles.primary-profile]
            type = "passthrough"
            target = "primary"
        "#,
        ConfigFormat::Toml,
    )?;
    let json_config = SwitchyardConfig::from_str(
        r#"
        {
          "targets": {
            "primary": {
              "model": "primary-model",
              "format": "openai",
              "base_url": "https://example.test/v1",
              "api_key": "test-key"
            }
          },
          "profiles": {
            "primary-profile": {
              "type": "passthrough",
              "target": "primary"
            }
          }
        }
        "#,
        ConfigFormat::Json,
    )?;
    let yaml_config = SwitchyardConfig::from_str(
        r#"
        targets:
          primary:
            model: primary-model
            format: openai
            base_url: https://example.test/v1
            api_key: test-key
        profiles:
          primary-profile:
            type: passthrough
            target: primary
        "#,
        ConfigFormat::Yaml,
    )?;

    assert_eq!(toml_config, json_config);
    assert_eq!(json_config, yaml_config);
    assert_eq!(yaml_config.build()?.len(), 1);
    Ok(())
}

// Ensures endpoint-level env placeholders are resolved before serde decode.
#[test]
fn interpolates_environment_placeholders_before_decoding_config() -> TestResult {
    let config = parse_with_test_env(
        r#"
            [endpoints.shared]
            base_url = "https://example.test/v1"
            api_key = "${SWITCHYARD_TEST_ENDPOINT_API_KEY}"
            timeout_secs = 5.0

            [targets.primary]
            model = "primary-model"
            format = "openai"
            endpoint = "shared"

            [profiles.primary-profile]
            type = "passthrough"
            target = "primary"
        "#,
        ConfigFormat::Toml,
        &[("SWITCHYARD_TEST_ENDPOINT_API_KEY", "resolved-key")],
    )?;

    let endpoint = config
        .endpoints
        .get(&switchyard_core::EndpointId::from_static("shared"))
        .ok_or_else(|| SwitchyardError::Other("shared endpoint missing".to_string()))?;
    assert_eq!(endpoint.api_key.as_deref(), Some("resolved-key"));
    assert_eq!(
        endpoint.base_url.as_deref(),
        Some("https://example.test/v1")
    );
    Ok(())
}

// Ensures nested JSON strings are interpolated wherever users can place data.
#[test]
fn interpolates_json_environment_placeholders_recursively() -> TestResult {
    let config = parse_with_test_env(
        r#"
        {
          "profiles": {
            "primary-profile": {
              "type": "passthrough",
              "target": "primary"
            }
          },
          "targets": {
            "primary": {
              "model": "primary-model",
              "format": "openai",
              "base_url": "https://${SWITCHYARD_TEST_JSON_HOST}/v1",
              "api_key": "${SWITCHYARD_TEST_JSON_SECRET}",
              "extra_headers": {
                "x-test-secret": "Bearer ${SWITCHYARD_TEST_JSON_SECRET}"
              },
              "extra_body": {
                "metadata": [
                  "${SWITCHYARD_TEST_JSON_SECRET}",
                  {"nested": "value-${SWITCHYARD_TEST_JSON_SECRET}"}
                ]
              }
            }
          }
        }
        "#,
        ConfigFormat::Json,
        &[
            ("SWITCHYARD_TEST_JSON_HOST", "example.test"),
            ("SWITCHYARD_TEST_JSON_SECRET", "resolved-json"),
        ],
    )?;

    let target = config
        .targets
        .get(&switchyard_core::LlmTargetId::from_static("primary"))
        .ok_or_else(|| SwitchyardError::Other("primary target missing".to_string()))?;
    assert_eq!(target.base_url.as_deref(), Some("https://example.test/v1"));
    assert_eq!(target.api_key.as_deref(), Some("resolved-json"));
    assert_eq!(
        target
            .extra_headers
            .get("x-test-secret")
            .map(String::as_str),
        Some("Bearer resolved-json")
    );

    let extra_body = target
        .extra_body
        .as_ref()
        .ok_or_else(|| SwitchyardError::Other("extra body missing".to_string()))?;
    assert_eq!(
        extra_body
            .pointer("/metadata/0")
            .and_then(serde_json::Value::as_str),
        Some("resolved-json")
    );
    assert_eq!(
        extra_body
            .pointer("/metadata/1/nested")
            .and_then(serde_json::Value::as_str),
        Some("value-resolved-json")
    );
    Ok(())
}

// Ensures nested YAML strings are interpolated wherever users can place data.
#[test]
fn interpolates_yaml_environment_placeholders_recursively() -> TestResult {
    let config = parse_with_test_env(
        r#"
        endpoints:
          shared:
            base_url: https://${SWITCHYARD_TEST_YAML_HOST}/v1
            api_key: ${SWITCHYARD_TEST_YAML_SECRET}
            timeout_secs: 5.0
        targets:
          primary:
            endpoint: shared
            model: primary-model
            format: openai
            extra_headers:
              x-test-secret: Bearer ${SWITCHYARD_TEST_YAML_SECRET}
            extra_body:
              metadata:
                - ${SWITCHYARD_TEST_YAML_SECRET}
                - nested: value-${SWITCHYARD_TEST_YAML_SECRET}
        profiles:
          primary-profile:
            type: passthrough
            target: primary
        "#,
        ConfigFormat::Yaml,
        &[
            ("SWITCHYARD_TEST_YAML_HOST", "example.test"),
            ("SWITCHYARD_TEST_YAML_SECRET", "resolved-yaml"),
        ],
    )?;

    let endpoint = config
        .endpoints
        .get(&switchyard_core::EndpointId::from_static("shared"))
        .ok_or_else(|| SwitchyardError::Other("shared endpoint missing".to_string()))?;
    assert_eq!(
        endpoint.base_url.as_deref(),
        Some("https://example.test/v1")
    );
    assert_eq!(endpoint.api_key.as_deref(), Some("resolved-yaml"));

    let target = config
        .targets
        .get(&switchyard_core::LlmTargetId::from_static("primary"))
        .ok_or_else(|| SwitchyardError::Other("primary target missing".to_string()))?;
    assert_eq!(
        target
            .extra_headers
            .get("x-test-secret")
            .map(String::as_str),
        Some("Bearer resolved-yaml")
    );
    assert_eq!(
        target
            .extra_body
            .as_ref()
            .and_then(|body| body.pointer("/metadata/0"))
            .and_then(serde_json::Value::as_str),
        Some("resolved-yaml")
    );
    assert_eq!(
        target
            .extra_body
            .as_ref()
            .and_then(|body| body.pointer("/metadata/1/nested"))
            .and_then(serde_json::Value::as_str),
        Some("value-resolved-yaml")
    );
    Ok(())
}

// Missing placeholders should fail at config load instead of reaching runtime.
#[test]
fn rejects_missing_environment_placeholders() -> TestResult {
    let error = match parse_with_test_env(
        r#"
            [targets.primary]
            model = "primary-model"
            format = "openai"
            api_key = "${SWITCHYARD_TEST_MISSING_API_KEY}"

            [profiles.primary-profile]
            type = "passthrough"
            target = "primary"
        "#,
        ConfigFormat::Toml,
        &[],
    ) {
        Ok(_) => {
            return Err(SwitchyardError::Other(
                "missing environment placeholder should fail".to_string(),
            )
            .into());
        }
        Err(error) => error,
    };

    assert!(error
        .to_string()
        .contains("SWITCHYARD_TEST_MISSING_API_KEY"));
    Ok(())
}

// Placeholder names must stay compatible with shell environment names.
#[test]
fn rejects_invalid_json_environment_placeholder_names() -> TestResult {
    let error = match SwitchyardConfig::from_str(
        r#"
        {
          "profiles": {
            "primary-profile": {
              "type": "passthrough",
              "target": "${1INVALID}"
            }
          }
        }
        "#,
        ConfigFormat::Json,
    ) {
        Ok(_) => {
            return Err(SwitchyardError::Other(
                "invalid environment placeholder name should fail".to_string(),
            )
            .into());
        }
        Err(error) => error,
    };

    assert!(error
        .to_string()
        .contains("invalid environment placeholder name"));
    Ok(())
}

// Unterminated placeholders should produce a precise config error.
#[test]
fn rejects_unterminated_json_environment_placeholders() -> TestResult {
    let error = match SwitchyardConfig::from_str(
        r#"
        {
          "profiles": {
            "primary-profile": {
              "type": "passthrough",
              "target": "${SWITCHYARD_TEST_UNTERMINATED"
            }
          }
        }
        "#,
        ConfigFormat::Json,
    ) {
        Ok(_) => {
            return Err(SwitchyardError::Other(
                "unterminated environment placeholder should fail".to_string(),
            )
            .into());
        }
        Err(error) => error,
    };

    assert!(error
        .to_string()
        .contains("unterminated environment placeholder"));
    Ok(())
}

// Strict profile structs should reject accidental or misspelled user fields in YAML too.
#[test]
fn rejects_unknown_yaml_profile_fields() -> TestResult {
    let error = match SwitchyardConfig::from_str(
        r#"
        targets:
          strong:
            model: strong-model
            format: openai
            base_url: https://example.test/v1
            api_key: test-key
          weak:
            model: weak-model
            format: openai
            base_url: https://example.test/v1
            api_key: test-key
        profiles:
          ab-test:
            type: random-routing
            strong: strong
            weak: weak
            strong_probability: 0.3
            tina: codes well
        "#,
        ConfigFormat::Yaml,
    ) {
        Ok(_) => {
            return Err(SwitchyardError::Other(
                "unknown profile field should fail YAML decode".to_string(),
            )
            .into());
        }
        Err(error) => error,
    };

    assert!(error.to_string().contains("unknown field"));
    assert!(error.to_string().contains("tina"));
    Ok(())
}

// Stats routes become public only when the config includes a stats-enabled profile.
#[test]
fn detects_configured_stats_components() -> TestResult {
    let config = SwitchyardConfig::from_str(
        r#"
            [targets.strong]
            model = "strong-model"
            format = "openai"
            base_url = "https://example.test/v1"
            api_key = "test-key"

            [targets.weak]
            model = "weak-model"
            format = "openai"
            base_url = "https://example.test/v1"
            api_key = "test-key"

            [profiles.primary-profile]
            type = "random-routing"
            strong = "strong"
            weak = "weak"
        "#,
        ConfigFormat::Toml,
    )?;

    assert!(config.build()?.stats_enabled());
    Ok(())
}

// Test-only parser path that avoids process-global environment mutation.
fn parse_with_test_env(
    raw: &str,
    format: ConfigFormat,
    variables: &[(&str, &str)],
) -> switchyard_core::Result<SwitchyardConfig> {
    let env_lookup = |name: &str| {
        variables
            .iter()
            .find_map(|(key, value)| (*key == name).then(|| (*value).to_string()))
            .ok_or(std::env::VarError::NotPresent)
    };
    SwitchyardConfig::from_str_with_env_lookup(raw, format, &env_lookup)
}
