// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for user-facing `SwitchyardConfig` profile expansion and advanced profiles.

mod support;

use std::collections::BTreeMap;
use std::error::Error;

use serde_json::json;
use switchyard_components::{
    AdvancedProfileConfig, BackendConfig, ComponentCatalog, GraphConfig, OpenAiNativeBackendConfig,
    PassthroughProfileConfig, ProfileConfig, ProfileConfigSpec, ProfileContext,
    RandomRoutingProfileConfig, RouteConfig, SwitchyardConfig,
};
use switchyard_core::{
    BackendId, ChatRequest, LlmTargetId, ModelId, ProfileId, Result, SwitchyardError,
};

use support::config::{expose_target, minimal_openai_config, openai_target, target_map};
use support::SequenceServer;

type TestResult = std::result::Result<(), Box<dyn Error + Send + Sync>>;

struct EmptyProfileConfig;

impl ProfileConfigSpec for EmptyProfileConfig {
    fn compile_graph(&self, context: &ProfileContext<'_>) -> Result<GraphConfig> {
        if context.profile_id().as_str() != "empty-profile" {
            return Err(SwitchyardError::InvalidConfig(
                "unexpected profile id in profile context".to_string(),
            ));
        }
        Ok(GraphConfig::empty())
    }

    fn build_graph(&self, context: &ProfileContext<'_>) -> Result<GraphConfig> {
        self.compile_graph(context)
    }
}

// User-facing configs should expand profiles into a runnable multi-route table.
#[tokio::test]
async fn switchyard_config_builds_table_from_user_facing_profiles() -> TestResult {
    let server = SequenceServer::json(vec![
        (
            200,
            json!({
                "id": "chatcmpl-strong",
                "object": "chat.completion",
                "model": "strong-model",
                "choices": [],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 4,
                    "total_tokens": 7
                }
            }),
        ),
        (
            200,
            json!({
                "id": "chatcmpl-weak",
                "object": "chat.completion",
                "model": "weak-model",
                "choices": [],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 6,
                    "total_tokens": 11
                }
            }),
        ),
    ])?;
    let base_url = format!("{}/v1", server.base_url());
    let strong = openai_target("strong", "strong-model", &base_url)?;
    let weak = openai_target("weak", "weak-model", &base_url)?;
    let mut targets = target_map([strong.clone(), weak.clone()]);
    targets
        .get_mut(&weak.id)
        .ok_or_else(|| SwitchyardError::Other("weak target missing".to_string()))?
        .expose = true;

    let config = SwitchyardConfig::new(
        targets,
        BTreeMap::from([
            (
                ProfileId::from_static("ab-test"),
                ProfileConfig::RandomRouting(RandomRoutingProfileConfig {
                    strong: strong.id,
                    weak: weak.id.clone(),
                    strong_probability: 1.0,
                    rng_seed: Some(42),
                    stats: true,
                }),
            ),
            (
                ProfileId::from_static("direct-weak-profile"),
                ProfileConfig::Passthrough(PassthroughProfileConfig { target: weak.id }),
            ),
        ]),
    );
    let table = config.build()?;

    assert!(table.stats_enabled());
    assert!(table.contains(&ModelId::from_static("ab-test")));
    assert!(table.contains(&ModelId::from_static("direct-weak-profile")));
    assert!(table.contains(&ModelId::from_static("weak")));
    assert!(table.contains(&ModelId::from_static("weak-model")));
    assert_eq!(
        table.model_entries().into_iter().collect::<Vec<_>>(),
        vec![
            (ModelId::from_static("ab-test"), "ab-test".to_string()),
            (
                ModelId::from_static("direct-weak-profile"),
                "weak-model".to_string()
            ),
            (ModelId::from_static("weak"), "weak-model".to_string()),
            (ModelId::from_static("weak-model"), "weak".to_string()),
        ]
    );

    let routed = table
        .call(ChatRequest::openai_chat(json!({
            "model": "ab-test",
            "messages": [],
            "stream": false
        })))
        .await?;
    assert_eq!(
        routed.body().and_then(|body| body.get("model")),
        Some(&json!("strong-model"))
    );

    let direct_target = table
        .call(ChatRequest::openai_chat(json!({
            "model": "weak",
            "messages": [],
            "stream": false
        })))
        .await?;
    assert_eq!(
        direct_target.body().and_then(|body| body.get("model")),
        Some(&json!("weak-model"))
    );

    let captured = server.captured()?;
    assert_eq!(captured.len(), 2);
    assert_eq!(captured[0].body["model"], json!("strong-model"));
    assert_eq!(captured[1].body["model"], json!("weak-model"));
    Ok(())
}

// The new root should reject misspelled profile fields before graph expansion.
#[test]
fn switchyard_config_rejects_unknown_profile_fields() {
    let invalid = serde_json::from_value::<SwitchyardConfig>(json!({
        "targets": {
            "strong": {
                "model": "strong-model",
                "format": "openai",
                "base_url": "https://strong.example.test/v1"
            },
            "weak": {
                "model": "weak-model",
                "format": "openai",
                "base_url": "https://weak.example.test/v1"
            }
        },
        "profiles": {
            "ab-test": {
                "type": "random-routing",
                "strong": "strong",
                "weak": "weak",
                "tina": "codes well"
            }
        }
    }));

    assert!(invalid.is_err());
}

// Profile routes and exposed direct-target aliases share one public model namespace.
#[test]
fn switchyard_config_rejects_profile_and_exposed_target_collisions() -> TestResult {
    let mut advanced = minimal_openai_config()?;
    expose_target(&mut advanced, "primary")?;
    let config = SwitchyardConfig::new(
        advanced.components.targets,
        BTreeMap::from([(
            ProfileId::from_static("primary"),
            ProfileConfig::Passthrough(PassthroughProfileConfig {
                target: LlmTargetId::from_static("primary"),
            }),
        )]),
    );

    let error = match config.validate() {
        Ok(_) => panic!("exposed target ID should collide with profile route ID"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("public id primary conflicts"),
        "expected {error:?} to mention the public target ID collision"
    );
    Ok(())
}

// Profile config contracts should receive the same profile identity during validation and build.
#[test]
fn profile_config_contexts_expose_profile_identity_and_shared_components() -> TestResult {
    let profile_id = ProfileId::from_static("empty-profile");
    let components = ComponentCatalog::default();
    let profile = EmptyProfileConfig;

    let config_context = ProfileContext::new(&profile_id, &components);
    profile.validate(&config_context)?;
    assert!(config_context.components().targets.is_empty());

    let build_context = config_context;
    let fragment = profile.build_graph(&build_context)?;
    assert!(fragment.is_empty());
    Ok(())
}

// AdvancedProfileConfig keeps the old detailed graph shape behind the profile contract.
#[test]
fn advanced_profile_preserves_detailed_graph_config_as_graph() -> TestResult {
    let config: AdvancedProfileConfig = minimal_openai_config()?;
    let profile_id = ProfileId::from_static("advanced-profile");
    let components = ComponentCatalog::default();
    let config_context = ProfileContext::new(&profile_id, &components);
    ProfileConfigSpec::validate(&config, &config_context)?;

    let fragment = ProfileConfigSpec::build_graph(&config, &config_context)?;
    assert_eq!(fragment.components, config.components);
    assert_eq!(fragment.backends, config.backends);
    assert_eq!(fragment.routes, config.routes);

    // The advanced profile remains runnable for graph-expert tests and tooling.
    let table = config.build()?;
    assert!(table.contains(&ModelId::from_static("primary-profile")));
    Ok(())
}

// Advanced profile fragments should reuse top-level targets instead of duplicating them.
#[test]
fn advanced_profile_validates_against_switchyard_config_shared_targets() -> TestResult {
    let target = openai_target("primary", "primary-model", "https://example.test/v1")?;
    let target_id = target.id.clone();
    let backend_id = BackendId::from_static("primary-backend");
    let route_id = ModelId::from_static("advanced-route");

    let advanced = GraphConfig {
        components: ComponentCatalog::default(),
        backends: BTreeMap::from([(
            backend_id.clone(),
            BackendConfig::OpenAiNative(OpenAiNativeBackendConfig { target: target_id }),
        )]),
        routes: BTreeMap::from([(route_id.clone(), RouteConfig::new(backend_id))]),
    };
    let config = SwitchyardConfig::new(
        target_map([target]),
        BTreeMap::from([(
            ProfileId::from_static("advanced-profile"),
            ProfileConfig::Advanced(advanced),
        )]),
    );

    config.validate()?;
    assert!(config.build()?.contains(&route_id));
    Ok(())
}

// Advanced profile validation should reject broken detailed graph configs before expansion.
#[test]
fn advanced_profile_rejects_invalid_detailed_graph_config() -> TestResult {
    let mut config = minimal_openai_config()?;
    config.backends.clear();

    let profile_id = ProfileId::from_static("advanced-profile");
    let components = ComponentCatalog::default();
    let config_context = ProfileContext::new(&profile_id, &components);
    let error = match ProfileConfigSpec::build_graph(&config, &config_context) {
        Ok(_) => panic!("invalid advanced profile should not build a graph"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("unknown backend"),
        "expected {error:?} to mention unknown backend"
    );
    Ok(())
}
