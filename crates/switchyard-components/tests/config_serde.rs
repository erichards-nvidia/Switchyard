// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use serde_json::json;
use switchyard_components::{
    AnthropicNativeBackendConfig, BackendConfig, ComponentCatalog, MiddlewareConfig,
    MultiLlmBackendConfig, OpenAiNativeBackendConfig, PipelineConfig,
    RandomRoutingRequestProcessorConfig, RequestProcessorConfig, ResponseProcessorConfig,
    StatsLlmBackendConfig, StatsRequestProcessorConfig, StatsResponseProcessorConfig,
    SwitchyardConfig,
};
use switchyard_core::{BackendId, LlmTargetId, ModelId, SwitchyardError};

use support::config::{
    assert_config_round_trip, assert_deserialize_fails, minimal_openai_config_json, object_mut,
    TestResult,
};

#[test]
fn macro_generated_config_enums_round_trip_all_variants_with_stable_tags() -> TestResult {
    assert_config_round_trip(
        RequestProcessorConfig::RandomRouting(RandomRoutingRequestProcessorConfig::new(
            LlmTargetId::from_static("strong"),
            LlmTargetId::from_static("weak"),
        )),
        "random_routing",
    )?;
    assert_config_round_trip(
        RequestProcessorConfig::Stats(StatsRequestProcessorConfig::default()),
        "stats",
    )?;
    assert_config_round_trip(
        ResponseProcessorConfig::Stats(StatsResponseProcessorConfig::default()),
        "stats",
    )?;
    assert_config_round_trip(
        BackendConfig::OpenAiNative(OpenAiNativeBackendConfig {
            target: LlmTargetId::from_static("openai"),
        }),
        "openai_native",
    )?;
    assert_config_round_trip(
        BackendConfig::AnthropicNative(AnthropicNativeBackendConfig {
            target: LlmTargetId::from_static("anthropic"),
        }),
        "anthropic_native",
    )?;
    assert_config_round_trip(
        BackendConfig::MultiLlm(MultiLlmBackendConfig::new([
            LlmTargetId::from_static("strong"),
            LlmTargetId::from_static("weak"),
        ])),
        "multi_llm",
    )?;
    assert_config_round_trip(
        BackendConfig::Stats(StatsLlmBackendConfig::new(BackendId::from_static("inner"))),
        "stats",
    )
}

#[test]
fn component_config_enums_are_strict_and_report_stable_types() -> TestResult {
    let stats = serde_json::from_value::<RequestProcessorConfig>(json!({
        "type": "stats"
    }))?;
    assert_eq!(stats.component_type(), "stats");

    let response_stats = serde_json::from_value::<ResponseProcessorConfig>(json!({
        "type": "stats"
    }))?;
    assert_eq!(response_stats.component_type(), "stats");

    assert_deserialize_fails::<RequestProcessorConfig>(
        json!({
            "type": "missing"
        }),
        "unknown request processor type should fail",
    )?;
    assert_deserialize_fails::<RequestProcessorConfig>(
        json!({
            "type": "stats",
            "extra": true
        }),
        "request processor unknown fields should fail",
    )?;
    assert_deserialize_fails::<RequestProcessorConfig>(
        json!({
            "type": "random_routing",
            "strong_target": "strong",
            "weak_target": "weak",
            "extra": true
        }),
        "random routing unknown fields should fail",
    )?;
    assert_deserialize_fails::<ResponseProcessorConfig>(
        json!({
            "type": "stats",
            "extra": true
        }),
        "response processor unknown fields should fail",
    )?;
    assert_deserialize_fails::<BackendConfig>(
        json!({
            "type": "openai_native",
            "target": "primary",
            "extra": true
        }),
        "backend unknown fields should fail",
    )?;
    assert_deserialize_fails::<BackendConfig>(
        json!({
            "target": "primary"
        }),
        "backend missing type should fail",
    )?;
    assert_deserialize_fails::<BackendConfig>(
        json!({
            "type": "openai"
        }),
        "backend type aliases should not be accepted",
    )?;
    Ok(())
}

#[test]
fn central_config_deserialization_rejects_typos_and_invalid_ids() -> TestResult {
    let mut top_level_typo = minimal_openai_config_json();
    top_level_typo["extra"] = json!(true);
    assert_deserialize_fails::<SwitchyardConfig>(
        top_level_typo,
        "top-level unknown fields should fail",
    )?;

    let mut chain_typo = minimal_openai_config_json();
    chain_typo["chain"]["primary-profile"]["backend_id"] = json!("primary-backend");
    assert_deserialize_fails::<SwitchyardConfig>(chain_typo, "chain unknown fields should fail")?;

    let mut pipeline_typo = minimal_openai_config_json();
    pipeline_typo["chain"]["primary-profile"]["request_processor"] = json!([]);
    assert_deserialize_fails::<SwitchyardConfig>(
        pipeline_typo,
        "pipeline unknown fields should fail",
    )?;

    let mut omitted_pipeline = minimal_openai_config_json();
    object_mut(&mut omitted_pipeline["chain"]["primary-profile"])?.remove("request_pipeline");
    object_mut(&mut omitted_pipeline["chain"]["primary-profile"])?.remove("response_pipeline");
    let decoded: SwitchyardConfig = serde_json::from_value(omitted_pipeline)?;
    let chain = decoded
        .chains
        .get(&ModelId::from_static("primary-profile"))
        .ok_or_else(|| SwitchyardError::Other("primary profile should decode".to_string()))?;
    assert!(chain.pipeline.request_pipeline.is_empty());
    assert!(chain.pipeline.response_pipeline.is_empty());
    assert_eq!(
        decoded.components.targets.keys().collect::<Vec<_>>(),
        vec![&LlmTargetId::from_static("primary")]
    );

    let empty_pipeline: PipelineConfig = serde_json::from_value(json!({}))?;
    assert!(empty_pipeline.request_pipeline.is_empty());
    assert!(empty_pipeline.response_pipeline.is_empty());

    let empty_components: ComponentCatalog = serde_json::from_value(json!({}))?;
    assert!(empty_components.targets.is_empty());
    assert!(empty_components.request_processors.is_empty());
    assert!(empty_components.response_processors.is_empty());

    let empty_middleware: MiddlewareConfig = serde_json::from_value(json!({}))?;
    assert!(empty_middleware.components.targets.is_empty());
    assert!(empty_middleware.pipeline.request_pipeline.is_empty());

    let mut endpoint_typo = minimal_openai_config_json();
    endpoint_typo["targets"]["primary"]["endpoint"]["timeout_sec"] = json!(5.0);
    assert_deserialize_fails::<SwitchyardConfig>(
        endpoint_typo,
        "endpoint unknown fields should fail",
    )?;

    let mut target_typo = minimal_openai_config_json();
    target_typo["targets"]["primary"]["extra_target_field"] = json!(true);
    assert_deserialize_fails::<SwitchyardConfig>(target_typo, "target unknown fields should fail")?;

    assert_deserialize_fails::<SwitchyardConfig>(
        json!({
            "chain": {
                "": {
                    "backend": "primary-backend"
                }
            },
            "targets": {},
            "request_processors": {},
            "response_processors": {},
            "backends": {}
        }),
        "empty chain id should fail",
    )?;

    assert_deserialize_fails::<SwitchyardConfig>(
        json!({
            "chain": {
                "primary-profile": {
                    "backend": ""
                }
            },
            "targets": {},
            "request_processors": {},
            "response_processors": {},
            "backends": {}
        }),
        "empty chain backend id should fail",
    )?;

    assert_deserialize_fails::<SwitchyardConfig>(
        json!({
            "chain": {
                "primary-profile": {
                    "backend": "primary-backend"
                }
            },
            "targets": {
                "": {
                    "id": "primary",
                    "model": "primary-model",
                    "format": "openai",
                    "endpoint": {}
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
        }),
        "empty target map key should fail",
    )
}
