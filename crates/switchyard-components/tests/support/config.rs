// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fmt::Debug;

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};
use switchyard_components::{
    BackendConfig, ChainConfig, ComponentCatalog, OpenAiNativeBackendConfig, SwitchyardConfig,
};
use switchyard_core::{
    BackendFormat, BackendId, EndpointConfig, LlmTarget, LlmTargetId, ModelId, Result,
    SwitchyardError,
};

pub type TestResult = std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>;

pub fn minimal_openai_config() -> Result<SwitchyardConfig> {
    let target = openai_target("primary", "primary-model", "https://example.test/v1")?;
    let target_id = target.id.clone();
    let backend_id = BackendId::from_static("primary-backend");
    Ok(SwitchyardConfig {
        components: ComponentCatalog {
            targets: target_map([target]),
            ..ComponentCatalog::default()
        },
        backends: BTreeMap::from([(
            backend_id.clone(),
            BackendConfig::OpenAiNative(OpenAiNativeBackendConfig { target: target_id }),
        )]),
        chains: BTreeMap::from([(
            ModelId::from_static("primary-profile"),
            ChainConfig::new(backend_id),
        )]),
    })
}

pub fn minimal_openai_config_json() -> Value {
    json!({
        "chain": {
            "primary-profile": {
                "backend": "primary-backend",
                "request_pipeline": [],
                "response_pipeline": []
            }
        },
        "targets": {
            "primary": {
                "id": "primary",
                "model": "primary-model",
                "format": "openai",
                "endpoint": {
                    "base_url": "https://example.test/v1",
                    "api_key": "test-key",
                    "timeout_secs": 5.0
                }
            }
        },
        "request_processors": {},
        "response_processors": {},
        "backends": {
            "primary-backend": {
                "type": "openai_native",
                "target": "primary"
            }
        }
    })
}

pub fn primary_chain_mut(config: &mut SwitchyardConfig) -> Result<&mut ChainConfig> {
    config
        .chains
        .get_mut(&ModelId::from_static("primary-profile"))
        .ok_or_else(|| SwitchyardError::Other("primary profile missing".to_string()))
}

pub fn object_mut(value: &mut Value) -> Result<&mut serde_json::Map<String, Value>> {
    value
        .as_object_mut()
        .ok_or_else(|| SwitchyardError::Other("value should be an object".to_string()))
}

pub fn assert_config_round_trip<T>(config: T, expected_type: &'static str) -> TestResult
where
    T: Clone + Debug + DeserializeOwned + PartialEq + Serialize,
{
    let value = serde_json::to_value(config.clone())?;
    let actual_type = value
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| SwitchyardError::Other("config value should include type".to_string()))?;
    assert_eq!(actual_type, expected_type);

    let decoded = serde_json::from_value::<T>(value)?;
    assert_eq!(decoded, config);
    Ok(())
}

pub fn assert_deserialize_fails<T>(value: Value, message: &'static str) -> TestResult
where
    T: DeserializeOwned,
{
    match serde_json::from_value::<T>(value) {
        Ok(_) => Err(SwitchyardError::Other(message.to_string()).into()),
        Err(_) => Ok(()),
    }
}

pub fn assert_invalid<T>(result: Result<T>, message: &'static str, expected: &str) -> TestResult {
    let error = error_from(result, message);
    assert!(
        error.to_string().contains(expected),
        "expected {error:?} to contain {expected:?}"
    );
    Ok(())
}

pub fn openai_target(id: &'static str, model: &'static str, base_url: &str) -> Result<LlmTarget> {
    Ok(LlmTarget {
        id: LlmTargetId::from_static(id),
        model: ModelId::from_static(model),
        format: BackendFormat::OpenAi,
        endpoint: EndpointConfig {
            base_url: Some(base_url.to_string()),
            api_key: Some("test-key".to_string()),
            timeout_secs: Some(5.0),
        },
        extra_body: None,
        extra_headers: BTreeMap::new(),
    })
}

pub fn anthropic_target(
    id: &'static str,
    model: &'static str,
    base_url: &str,
) -> Result<LlmTarget> {
    Ok(LlmTarget {
        id: LlmTargetId::from_static(id),
        model: ModelId::from_static(model),
        format: BackendFormat::Anthropic,
        endpoint: EndpointConfig {
            base_url: Some(base_url.to_string()),
            api_key: Some("test-key".to_string()),
            timeout_secs: Some(5.0),
        },
        extra_body: None,
        extra_headers: BTreeMap::new(),
    })
}

pub fn target_map(
    targets: impl IntoIterator<Item = LlmTarget>,
) -> BTreeMap<LlmTargetId, LlmTarget> {
    targets
        .into_iter()
        .map(|target| (target.id.clone(), target))
        .collect()
}

pub fn error_from<T>(result: Result<T>, message: &'static str) -> SwitchyardError {
    match result {
        Ok(_) => panic!("{message}"),
        Err(error) => error,
    }
}
