// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for built-in profile expansion into detailed graph configs.

mod support;

use std::error::Error;

use serde_json::json;
use switchyard_components::{
    BackendConfig, ComponentCatalog, PassthroughProfileConfig, ProfileConfigSpec, ProfileContext,
    RandomRoutingProfileConfig, RandomRoutingRequestProcessorConfig, RequestProcessorConfig,
    TargetConfig,
};
use switchyard_core::{
    BackendFormat, BackendId, ComponentId, LlmTargetId, ModelId, ProfileId, SwitchyardError,
};

use support::config::{anthropic_target, openai_target, target_map};

type TestResult = std::result::Result<(), Box<dyn Error + Send + Sync>>;

// Passthrough profiles should compile one target into a native backend and public profile route.
#[test]
fn passthrough_profile_expands_openai_target_to_native_route() -> TestResult {
    let target_id = LlmTargetId::from_static("primary");
    let components = ComponentCatalog {
        targets: target_map([openai_target(
            "primary",
            "openai-model",
            "https://example.test/v1",
        )?]),
        ..ComponentCatalog::default()
    };
    let profile_id = ProfileId::from_static("direct-openai");
    let profile = PassthroughProfileConfig {
        target: target_id.clone(),
    };

    assert_eq!(profile.profile_type(), "passthrough");
    let context = ProfileContext::new(&profile_id, &components);
    let fragment = ProfileConfigSpec::build_graph(&profile, &context)?;
    let backend_id = BackendId::from_static("direct-openai-backend");
    let route_id = ModelId::from_static("direct-openai");

    assert_eq!(fragment.components, ComponentCatalog::default());
    match fragment.backends.get(&backend_id) {
        Some(BackendConfig::OpenAiNative(config)) => assert_eq!(config.target, target_id),
        Some(other) => panic!("expected OpenAI native backend, got {other:?}"),
        None => panic!("passthrough profile should create a backend"),
    }
    let route = fragment.routes.get(&route_id).ok_or_else(|| {
        SwitchyardError::Other("passthrough profile should create a route".to_string())
    })?;
    assert_eq!(route.backend, backend_id);
    assert_eq!(route.display_name.as_deref(), Some("openai-model"));
    Ok(())
}

// Passthrough profiles should select the Anthropic native backend for Anthropic targets.
#[test]
fn passthrough_profile_expands_anthropic_target_to_native_route() -> TestResult {
    let target_id = LlmTargetId::from_static("anthropic-primary");
    let components = ComponentCatalog {
        targets: target_map([anthropic_target(
            "anthropic-primary",
            "claude-model",
            "https://anthropic.example.test",
        )?]),
        ..ComponentCatalog::default()
    };
    let profile_id = ProfileId::from_static("direct-anthropic");
    let profile = PassthroughProfileConfig {
        target: target_id.clone(),
    };

    let fragment =
        ProfileConfigSpec::build_graph(&profile, &ProfileContext::new(&profile_id, &components))?;
    match fragment
        .backends
        .get(&BackendId::from_static("direct-anthropic-backend"))
    {
        Some(BackendConfig::AnthropicNative(config)) => assert_eq!(config.target, target_id),
        Some(other) => panic!("expected Anthropic native backend, got {other:?}"),
        None => panic!("passthrough profile should create an Anthropic backend"),
    }
    Ok(())
}

// Passthrough profile serde should reject stale fields before validation runs.
#[test]
fn passthrough_profile_rejects_unknown_fields() {
    let invalid = serde_json::from_value::<PassthroughProfileConfig>(json!({
        "target": "primary",
        "request_pipeline": []
    }));

    assert!(invalid.is_err());
}

// Passthrough profiles should reject missing targets through the shared profile contract.
#[test]
fn passthrough_profile_rejects_missing_target() -> TestResult {
    let profile_id = ProfileId::from_static("direct-missing");
    let components = ComponentCatalog::default();
    let profile = PassthroughProfileConfig {
        target: LlmTargetId::from_static("missing"),
    };

    let error = match ProfileConfigSpec::build_graph(
        &profile,
        &ProfileContext::new(&profile_id, &components),
    ) {
        Ok(_) => panic!("passthrough profile should reject missing targets"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("target missing is not configured"),
        "expected {error:?} to mention missing target"
    );
    Ok(())
}

// Passthrough profiles need a concrete native format before backend expansion.
#[test]
fn passthrough_profile_rejects_auto_format_targets() -> TestResult {
    let target_id = LlmTargetId::from_static("auto-target");
    let mut components = ComponentCatalog::default();
    components.targets.insert(
        target_id.clone(),
        TargetConfig::new(ModelId::from_static("auto-model"), BackendFormat::Auto),
    );
    let profile_id = ProfileId::from_static("direct-auto");
    let profile = PassthroughProfileConfig { target: target_id };

    let error =
        match ProfileConfigSpec::validate(&profile, &ProfileContext::new(&profile_id, &components))
        {
            Ok(_) => panic!("passthrough profile should reject unresolved formats"),
            Err(error) => error,
        };
    assert!(
        error.to_string().contains("concrete backend format"),
        "expected {error:?} to mention concrete format"
    );
    Ok(())
}

// Random-routing profiles should generate the full stats-enabled chain by default.
#[test]
fn random_routing_profile_expands_default_stats_chain() -> TestResult {
    let strong = LlmTargetId::from_static("strong");
    let weak = LlmTargetId::from_static("weak");
    let components = ComponentCatalog {
        targets: target_map([
            openai_target("strong", "strong-model", "https://strong.example.test/v1")?,
            openai_target("weak", "weak-model", "https://weak.example.test/v1")?,
        ]),
        ..ComponentCatalog::default()
    };
    let profile_id = ProfileId::from_static("ab-test");
    let profile: RandomRoutingProfileConfig = serde_json::from_value(json!({
        "strong": "strong",
        "weak": "weak",
        "strong_probability": 0.3,
        "rng_seed": 42
    }))?;

    assert_eq!(profile.profile_type(), "random-routing");
    let fragment =
        ProfileConfigSpec::build_graph(&profile, &ProfileContext::new(&profile_id, &components))?;

    assert_eq!(fragment.components.request_processors.len(), 2);
    assert_eq!(fragment.components.response_processors.len(), 1);
    match fragment
        .components
        .request_processors
        .get(&ComponentId::from_static("ab-test-route"))
    {
        Some(RequestProcessorConfig::RandomRouting(config)) => {
            assert_eq!(
                config,
                &RandomRoutingRequestProcessorConfig {
                    strong_target: strong.clone(),
                    weak_target: weak.clone(),
                    strong_probability: 0.3,
                    rng_seed: Some(42),
                }
            );
        }
        Some(other) => panic!("expected random routing processor, got {other:?}"),
        None => panic!("random-routing profile should create a route processor"),
    }

    match fragment
        .backends
        .get(&BackendId::from_static("ab-test-router"))
    {
        Some(BackendConfig::MultiLlm(config)) => {
            assert_eq!(config.targets, vec![strong, weak.clone()]);
            assert_eq!(config.default_target, Some(weak));
        }
        Some(other) => panic!("expected multi-LLM backend, got {other:?}"),
        None => panic!("random-routing profile should create a raw router backend"),
    }
    match fragment
        .backends
        .get(&BackendId::from_static("ab-test-router-stats"))
    {
        Some(BackendConfig::Stats(config)) => {
            assert_eq!(config.inner, BackendId::from_static("ab-test-router"));
        }
        Some(other) => panic!("expected stats backend wrapper, got {other:?}"),
        None => panic!("random-routing profile should create a stats backend wrapper"),
    }

    let route = fragment
        .routes
        .get(&ModelId::from_static("ab-test"))
        .ok_or_else(|| {
            SwitchyardError::Other("random-routing profile should create a route".to_string())
        })?;
    assert_eq!(
        route.backend,
        BackendId::from_static("ab-test-router-stats")
    );
    assert_eq!(
        route.request_pipeline,
        vec![
            ComponentId::from_static("ab-test-stats-in"),
            ComponentId::from_static("ab-test-route")
        ]
    );
    assert_eq!(
        route.response_pipeline,
        vec![ComponentId::from_static("ab-test-stats-out")]
    );
    assert_eq!(route.display_name.as_deref(), Some("ab-test"));
    Ok(())
}

// Random-routing profiles should be able to omit stats when a host wants only routing.
#[test]
fn random_routing_profile_can_disable_stats_chain() -> TestResult {
    let components = ComponentCatalog {
        targets: target_map([
            openai_target("strong", "strong-model", "https://strong.example.test/v1")?,
            openai_target("weak", "weak-model", "https://weak.example.test/v1")?,
        ]),
        ..ComponentCatalog::default()
    };
    let profile_id = ProfileId::from_static("ab-test");
    let profile: RandomRoutingProfileConfig = serde_json::from_value(json!({
        "strong": "strong",
        "weak": "weak",
        "stats": false
    }))?;

    let fragment =
        ProfileConfigSpec::build_graph(&profile, &ProfileContext::new(&profile_id, &components))?;
    assert_eq!(fragment.components.request_processors.len(), 1);
    assert!(fragment.components.response_processors.is_empty());
    assert_eq!(fragment.backends.len(), 1);

    let route = fragment
        .routes
        .get(&ModelId::from_static("ab-test"))
        .ok_or_else(|| {
            SwitchyardError::Other("random-routing profile should create a route".to_string())
        })?;
    assert_eq!(route.backend, BackendId::from_static("ab-test-router"));
    assert_eq!(
        route.request_pipeline,
        vec![ComponentId::from_static("ab-test-route")]
    );
    assert!(route.response_pipeline.is_empty());
    Ok(())
}

// Random-routing profile validation should reject unknown config fields at parse time.
#[test]
fn random_routing_profile_rejects_unknown_fields() {
    let invalid = serde_json::from_value::<RandomRoutingProfileConfig>(json!({
        "strong": "strong",
        "weak": "weak",
        "tina": "codes well"
    }));

    assert!(invalid.is_err());
}

// Random-routing profile validation should reject missing targets before expansion.
#[test]
fn random_routing_profile_rejects_missing_targets() -> TestResult {
    let profile_id = ProfileId::from_static("ab-test");
    let components = ComponentCatalog::default();
    let profile = RandomRoutingProfileConfig {
        strong: LlmTargetId::from_static("strong"),
        weak: LlmTargetId::from_static("weak"),
        strong_probability: 0.5,
        rng_seed: None,
        stats: true,
    };

    let error =
        match ProfileConfigSpec::validate(&profile, &ProfileContext::new(&profile_id, &components))
        {
            Ok(_) => panic!("random-routing profile should reject missing targets"),
            Err(error) => error,
        };
    assert!(
        error.to_string().contains("strong_target references"),
        "expected {error:?} to mention the missing strong target"
    );
    Ok(())
}

// Random-routing profile validation should reject probabilities outside [0, 1].
#[test]
fn random_routing_profile_rejects_invalid_probability() -> TestResult {
    let components = ComponentCatalog {
        targets: target_map([
            openai_target("strong", "strong-model", "https://strong.example.test/v1")?,
            openai_target("weak", "weak-model", "https://weak.example.test/v1")?,
        ]),
        ..ComponentCatalog::default()
    };
    let profile_id = ProfileId::from_static("ab-test");
    let profile = RandomRoutingProfileConfig {
        strong: LlmTargetId::from_static("strong"),
        weak: LlmTargetId::from_static("weak"),
        strong_probability: f64::NAN,
        rng_seed: None,
        stats: true,
    };

    let error =
        match ProfileConfigSpec::validate(&profile, &ProfileContext::new(&profile_id, &components))
        {
            Ok(_) => panic!("random-routing profile should reject invalid probabilities"),
            Err(error) => error,
        };
    assert!(
        error.to_string().contains("strong_probability"),
        "expected {error:?} to mention strong_probability"
    );
    Ok(())
}

// Random-routing profile validation should reject duplicate strong/weak targets.
#[test]
fn random_routing_profile_rejects_duplicate_targets() -> TestResult {
    let components = ComponentCatalog {
        targets: target_map([openai_target(
            "shared",
            "shared-model",
            "https://shared.example.test/v1",
        )?]),
        ..ComponentCatalog::default()
    };
    let profile_id = ProfileId::from_static("ab-test");
    let profile = RandomRoutingProfileConfig {
        strong: LlmTargetId::from_static("shared"),
        weak: LlmTargetId::from_static("shared"),
        strong_probability: 0.5,
        rng_seed: None,
        stats: true,
    };

    let error =
        match ProfileConfigSpec::validate(&profile, &ProfileContext::new(&profile_id, &components))
        {
            Ok(_) => panic!("random-routing profile should reject duplicate targets"),
            Err(error) => error,
        };
    assert!(
        error
            .to_string()
            .contains("duplicate multi_llm target reference"),
        "expected {error:?} to mention duplicate target references"
    );
    Ok(())
}

// Random-routing profiles should reject unresolved target formats.
#[test]
fn random_routing_profile_rejects_auto_format_targets() -> TestResult {
    let mut components = ComponentCatalog {
        targets: target_map([openai_target(
            "weak",
            "weak-model",
            "https://weak.example.test/v1",
        )?]),
        ..ComponentCatalog::default()
    };
    components.targets.insert(
        LlmTargetId::from_static("strong"),
        TargetConfig::new(ModelId::from_static("auto-model"), BackendFormat::Auto),
    );
    let profile_id = ProfileId::from_static("ab-test");
    let profile = RandomRoutingProfileConfig {
        strong: LlmTargetId::from_static("strong"),
        weak: LlmTargetId::from_static("weak"),
        strong_probability: 0.5,
        rng_seed: None,
        stats: true,
    };

    let error =
        match ProfileConfigSpec::validate(&profile, &ProfileContext::new(&profile_id, &components))
        {
            Ok(_) => panic!("random-routing profile should reject auto target formats"),
            Err(error) => error,
        };
    assert!(
        error.to_string().contains("resolved backend format"),
        "expected {error:?} to mention unresolved target format"
    );
    Ok(())
}
