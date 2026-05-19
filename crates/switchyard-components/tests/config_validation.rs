// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Validation tests for central config references and component subconfigs.

mod support;

use std::collections::BTreeMap;

use switchyard_components::{
    AnthropicNativeBackendConfig, BackendConfig, ComponentCatalog, MultiLlmBackendConfig,
    OpenAiNativeBackendConfig, PipelineConfig, RandomRoutingRequestProcessorConfig,
    RequestProcessorConfig, ResponseProcessorConfig, RouteConfig, StatsLlmBackendConfig,
    StatsRequestProcessorConfig, StatsResponseProcessorConfig, SwitchyardConfig, TargetConfig,
};
use switchyard_core::{
    BackendFormat, BackendId, ComponentId, EndpointConfig, EndpointId, LlmTargetId, ModelId,
};

use support::config::{
    anthropic_target, assert_invalid, expose_target, minimal_openai_config, openai_target,
    primary_route_mut, target_map, TestResult,
};

// Covers route-level reference validation and unused component rejection.
#[test]
fn config_validation_rejects_bad_route_references_and_unused_components() -> TestResult {
    let mut empty = minimal_openai_config()?;
    empty.routes.clear();
    assert_invalid(
        empty.validate(),
        "empty route map should fail",
        "at least one route",
    )?;

    let mut missing = minimal_openai_config()?;
    primary_route_mut(&mut missing)?
        .pipeline
        .request_pipeline
        .push(ComponentId::from_static("missing"));
    assert_invalid(
        missing.validate(),
        "missing request processor should fail",
        "unknown request processor missing",
    )?;

    let mut missing_backend = minimal_openai_config()?;
    primary_route_mut(&mut missing_backend)?.backend = BackendId::from_static("missing-backend");
    assert_invalid(
        missing_backend.validate(),
        "missing backend should fail",
        "references unknown backend missing-backend",
    )?;

    let mut unused_backend = minimal_openai_config()?;
    unused_backend.backends.insert(
        BackendId::from_static("unused-backend"),
        BackendConfig::OpenAiNative(OpenAiNativeBackendConfig {
            target: LlmTargetId::from_static("primary"),
        }),
    );
    assert_invalid(
        unused_backend.validate(),
        "unused backend should fail",
        "backend unused-backend is configured but not referenced by the routes",
    )?;

    let mut wrapped_backend = minimal_openai_config()?;
    wrapped_backend.backends.insert(
        BackendId::from_static("stats-backend"),
        BackendConfig::Stats(StatsLlmBackendConfig::new(BackendId::from_static(
            "primary-backend",
        ))),
    );
    primary_route_mut(&mut wrapped_backend)?.backend = BackendId::from_static("stats-backend");
    wrapped_backend.validate()?;

    let mut unused = minimal_openai_config()?;
    unused.components.request_processors.insert(
        ComponentId::from_static("unused"),
        RequestProcessorConfig::Stats(StatsRequestProcessorConfig::default()),
    );
    assert_invalid(
        unused.validate(),
        "unused request processor should fail",
        "request processor unused is configured but not referenced by the routes",
    )?;

    let mut duplicate = minimal_openai_config()?;
    let stats_id = ComponentId::from_static("stats");
    primary_route_mut(&mut duplicate)?.pipeline.request_pipeline =
        vec![stats_id.clone(), stats_id.clone()];
    duplicate.components.request_processors.insert(
        stats_id,
        RequestProcessorConfig::Stats(StatsRequestProcessorConfig::default()),
    );
    assert_invalid(
        duplicate.validate(),
        "duplicate request processor order should fail",
        "duplicate request pipeline processor reference stats",
    )?;

    let mut missing_response = minimal_openai_config()?;
    primary_route_mut(&mut missing_response)?
        .pipeline
        .response_pipeline
        .push(ComponentId::from_static("missing-response"));
    assert_invalid(
        missing_response.validate(),
        "missing response processor should fail",
        "unknown response processor missing-response",
    )?;

    let mut unused_response = minimal_openai_config()?;
    unused_response.components.response_processors.insert(
        ComponentId::from_static("unused-response"),
        ResponseProcessorConfig::Stats(StatsResponseProcessorConfig::default()),
    );
    assert_invalid(
        unused_response.validate(),
        "unused response processor should fail",
        "response processor unused-response is configured but not referenced by the routes",
    )?;

    let mut duplicate_response = minimal_openai_config()?;
    let stats_out_id = ComponentId::from_static("stats_out");
    primary_route_mut(&mut duplicate_response)?
        .pipeline
        .response_pipeline = vec![stats_out_id.clone(), stats_out_id.clone()];
    duplicate_response.components.response_processors.insert(
        stats_out_id,
        ResponseProcessorConfig::Stats(StatsResponseProcessorConfig::default()),
    );
    assert_invalid(
        duplicate_response.validate(),
        "duplicate response processor order should fail",
        "duplicate response pipeline processor reference stats_out",
    )?;
    Ok(())
}

// Reusing a processor across multiple routes should be valid and non-duplicative.
#[test]
fn config_validation_allows_components_reused_across_multiple_routes() -> TestResult {
    let mut config = minimal_openai_config()?;
    let backend_id = BackendId::from_static("primary-backend");
    let stats_id = ComponentId::from_static("stats");
    config.components.request_processors.insert(
        stats_id.clone(),
        RequestProcessorConfig::Stats(StatsRequestProcessorConfig::default()),
    );
    config.routes.insert(
        ModelId::from_static("secondary-profile"),
        RouteConfig::with_pipeline(backend_id, PipelineConfig::new([stats_id.clone()], [])),
    );
    primary_route_mut(&mut config)?.pipeline.request_pipeline = vec![stats_id];

    config.validate()?;
    Ok(())
}

// Exposed direct targets must not collide with routes or with other exposed targets.
#[test]
fn config_validation_rejects_ambiguous_direct_target_exports() -> TestResult {
    let mut target_id_route_conflict = minimal_openai_config()?;
    // Once exposed, the target ID becomes a public model table key.
    expose_target(&mut target_id_route_conflict, "primary")?;
    target_id_route_conflict.routes.insert(
        ModelId::from_static("primary"),
        RouteConfig::new(BackendId::from_static("primary-backend")),
    );
    assert_invalid(
        target_id_route_conflict.validate(),
        "target public id should not collide with configured route id",
        "target primary public id primary conflicts with route primary",
    )?;

    let mut target_model_route_conflict = minimal_openai_config()?;
    // Once exposed, the upstream model name also becomes a public model key.
    expose_target(&mut target_model_route_conflict, "primary")?;
    target_model_route_conflict.routes.insert(
        ModelId::from_static("primary-model"),
        RouteConfig::new(BackendId::from_static("primary-backend")),
    );
    assert_invalid(
        target_model_route_conflict.validate(),
        "target public model should not collide with configured route id",
        "target primary public model primary-model conflicts with route primary-model",
    )?;

    let mut repeated_target_model = minimal_openai_config()?;
    // Two exposed targets cannot advertise the same upstream model alias.
    expose_target(&mut repeated_target_model, "primary")?;
    let secondary = openai_target("secondary", "primary-model", "https://example.test/v1")?;
    repeated_target_model
        .components
        .targets
        .insert(LlmTargetId::from_static("secondary"), {
            let mut target = TargetConfig::from_target(secondary);
            target.expose = true;
            target
        });
    assert_invalid(
        repeated_target_model.validate(),
        "targets with the same model should not create ambiguous direct routes",
        "target secondary public model primary-model conflicts with target primary",
    )?;
    Ok(())
}

// Pipeline-only configs validate independently from server route tables.
#[test]
fn middleware_config_rejects_unused_components_independently_of_server_routes() -> TestResult {
    let mut config = switchyard_components::MiddlewareConfig::new(
        ComponentCatalog::new(
            BTreeMap::new(),
            BTreeMap::from([(
                ComponentId::from_static("unused"),
                RequestProcessorConfig::Stats(StatsRequestProcessorConfig::default()),
            )]),
            BTreeMap::new(),
        ),
        PipelineConfig::default(),
    );
    assert_invalid(
        config.validate(),
        "middleware unused processor should fail",
        "request processor unused is configured but not referenced by the middleware pipeline",
    )?;

    config.pipeline.request_pipeline = vec![ComponentId::from_static("missing")];
    assert_invalid(
        config.validate(),
        "middleware missing processor should fail",
        "unknown request processor missing",
    )
}

// Backend target lists and backend formats must be concrete before build.
#[test]
fn config_validation_rejects_invalid_multi_llm_targets_and_unresolved_formats() -> TestResult {
    let mut duplicate_targets = minimal_openai_config()?;
    let primary_id = LlmTargetId::from_static("primary");
    duplicate_targets.backends.insert(
        BackendId::from_static("primary-backend"),
        BackendConfig::MultiLlm(MultiLlmBackendConfig::new([
            primary_id.clone(),
            primary_id.clone(),
        ])),
    );
    assert_invalid(
        duplicate_targets.validate(),
        "duplicate multi_llm targets should fail",
        "duplicate multi_llm target reference primary",
    )?;

    let mut auto_format = minimal_openai_config()?;
    let mut target = openai_target("primary", "primary-model", "https://example.test/v1")?;
    target.format = BackendFormat::Auto;
    auto_format.components.targets.insert(
        LlmTargetId::from_static("primary"),
        TargetConfig::from_target(target),
    );
    assert_invalid(
        auto_format.validate(),
        "auto format target should fail",
        "must have OpenAi format",
    )?;
    Ok(())
}

// Shared endpoints must be both referenced and present.
#[test]
fn config_validation_rejects_missing_and_unused_shared_endpoints() -> TestResult {
    let mut missing_endpoint = minimal_openai_config()?;
    let target = missing_endpoint
        .components
        .targets
        .get_mut(&LlmTargetId::from_static("primary"))
        .ok_or_else(|| switchyard_core::SwitchyardError::Other("primary missing".to_string()))?;
    target.endpoint = Some(EndpointId::from_static("missing"));
    assert_invalid(
        missing_endpoint.validate(),
        "missing shared endpoint should fail",
        "references unknown endpoint missing",
    )?;

    let mut unused_endpoint = minimal_openai_config()?;
    unused_endpoint
        .components
        .endpoints
        .insert(EndpointId::from_static("unused"), EndpointConfig::default());
    assert_invalid(
        unused_endpoint.validate(),
        "unused shared endpoint should fail",
        "endpoint unused is configured but not referenced by any target",
    )
}

// Request processors cannot select targets the configured backend cannot serve.
#[test]
fn config_validation_rejects_selected_targets_that_backend_cannot_serve() -> TestResult {
    let strong = openai_target("strong", "strong-model", "https://example.test/v1")?;
    let weak = openai_target("weak", "weak-model", "https://example.test/v1")?;
    let route_id = ComponentId::from_static("route");
    let router_id = BackendId::from_static("router");

    let config = SwitchyardConfig {
        components: ComponentCatalog::new(
            target_map([strong.clone(), weak.clone()]),
            BTreeMap::from([(
                route_id.clone(),
                RequestProcessorConfig::RandomRouting(RandomRoutingRequestProcessorConfig {
                    strong_target: strong.id.clone(),
                    weak_target: weak.id.clone(),
                    strong_probability: 0.5,
                    rng_seed: None,
                }),
            )]),
            BTreeMap::new(),
        ),
        backends: BTreeMap::from([(
            router_id.clone(),
            BackendConfig::MultiLlm(MultiLlmBackendConfig::new([strong.id.clone()])),
        )]),
        routes: BTreeMap::from([(
            ModelId::from_static("random-profile"),
            RouteConfig::with_pipeline(router_id, PipelineConfig::new([route_id], [])),
        )]),
    };
    assert_invalid(
        config.validate(),
        "random routing should not feed a target the backend cannot serve",
        "can select target weak, but backend router accepts: strong",
    )?;

    let route_id = ComponentId::from_static("route");
    let raw_router_id = BackendId::from_static("raw-router");
    let stats_router_id = BackendId::from_static("stats-router");
    let wrapped = SwitchyardConfig {
        components: ComponentCatalog::new(
            target_map([strong.clone(), weak.clone()]),
            BTreeMap::from([(
                route_id.clone(),
                RequestProcessorConfig::RandomRouting(RandomRoutingRequestProcessorConfig {
                    strong_target: strong.id.clone(),
                    weak_target: weak.id.clone(),
                    strong_probability: 0.5,
                    rng_seed: None,
                }),
            )]),
            BTreeMap::new(),
        ),
        backends: BTreeMap::from([
            (
                raw_router_id.clone(),
                BackendConfig::MultiLlm(MultiLlmBackendConfig::new([strong.id.clone()])),
            ),
            (
                stats_router_id.clone(),
                BackendConfig::Stats(StatsLlmBackendConfig::new(raw_router_id)),
            ),
        ]),
        routes: BTreeMap::from([(
            ModelId::from_static("random-profile"),
            RouteConfig::with_pipeline(stats_router_id, PipelineConfig::new([route_id], [])),
        )]),
    };
    assert_invalid(
        wrapped.validate(),
        "stats backend wrapper should forward inner backend target compatibility",
        "can select target weak, but backend stats-router accepts: strong",
    )?;

    let route_id = ComponentId::from_static("route");
    let native_backend_id = BackendId::from_static("native");
    let native = SwitchyardConfig {
        components: ComponentCatalog::new(
            target_map([strong.clone(), weak.clone()]),
            BTreeMap::from([(
                route_id.clone(),
                RequestProcessorConfig::RandomRouting(RandomRoutingRequestProcessorConfig {
                    strong_target: strong.id,
                    weak_target: weak.id,
                    strong_probability: 0.5,
                    rng_seed: None,
                }),
            )]),
            BTreeMap::new(),
        ),
        backends: BTreeMap::from([(
            native_backend_id.clone(),
            BackendConfig::OpenAiNative(OpenAiNativeBackendConfig {
                target: LlmTargetId::from_static("strong"),
            }),
        )]),
        routes: BTreeMap::from([(
            ModelId::from_static("random-profile"),
            RouteConfig::with_pipeline(native_backend_id, PipelineConfig::new([route_id], [])),
        )]),
    };
    assert_invalid(
        native.validate(),
        "native backend should reject request processors that can select a different target",
        "can select target weak, but backend native accepts: strong",
    )
}

// Request processor configs own their own validation invariants.
#[test]
fn config_validation_delegates_to_request_processor_subconfigs() -> TestResult {
    let mut missing_target = minimal_openai_config()?;
    let route_id = ComponentId::from_static("route");
    primary_route_mut(&mut missing_target)?
        .pipeline
        .request_pipeline = vec![route_id.clone()];
    missing_target.components.request_processors.insert(
        route_id,
        RequestProcessorConfig::RandomRouting(RandomRoutingRequestProcessorConfig {
            strong_target: LlmTargetId::from_static("missing"),
            weak_target: LlmTargetId::from_static("primary"),
            strong_probability: 0.5,
            rng_seed: None,
        }),
    );
    assert_invalid(
        missing_target.validate(),
        "random routing missing target should fail",
        "strong_target references invalid target missing: invalid configuration: target missing is not configured",
    )?;

    let mut invalid_probability = minimal_openai_config()?;
    let route_id = ComponentId::from_static("route");
    primary_route_mut(&mut invalid_probability)?
        .pipeline
        .request_pipeline = vec![route_id.clone()];
    invalid_probability.components.request_processors.insert(
        route_id,
        RequestProcessorConfig::RandomRouting(RandomRoutingRequestProcessorConfig {
            strong_target: LlmTargetId::from_static("primary"),
            weak_target: LlmTargetId::from_static("primary"),
            strong_probability: f64::NAN,
            rng_seed: None,
        }),
    );
    assert_invalid(
        invalid_probability.validate(),
        "random routing invalid probability should fail",
        "strong_probability must be finite",
    )
}

// Backend configs own target-format and wrapper validation invariants.
#[test]
fn config_validation_delegates_to_backend_subconfigs() -> TestResult {
    let mut missing_native_target = minimal_openai_config()?;
    missing_native_target.backends.insert(
        BackendId::from_static("primary-backend"),
        BackendConfig::OpenAiNative(OpenAiNativeBackendConfig {
            target: LlmTargetId::from_static("missing"),
        }),
    );
    assert_invalid(
        missing_native_target.validate(),
        "native backend missing target should fail",
        "target missing is not configured",
    )?;

    let mut wrong_openai_format = minimal_openai_config()?;
    let anthropic = anthropic_target(
        "anthropic",
        "anthropic-model",
        "https://anthropic.example.test",
    )?;
    wrong_openai_format.components.targets.insert(
        anthropic.id.clone(),
        TargetConfig::from_target(anthropic.clone()),
    );
    wrong_openai_format.backends.insert(
        BackendId::from_static("primary-backend"),
        BackendConfig::OpenAiNative(OpenAiNativeBackendConfig {
            target: anthropic.id,
        }),
    );
    assert_invalid(
        wrong_openai_format.validate(),
        "openai native backend should reject anthropic target format",
        "must have OpenAi format",
    )?;

    let mut wrong_anthropic_format = minimal_openai_config()?;
    wrong_anthropic_format.backends.insert(
        BackendId::from_static("primary-backend"),
        BackendConfig::AnthropicNative(AnthropicNativeBackendConfig {
            target: LlmTargetId::from_static("primary"),
        }),
    );
    assert_invalid(
        wrong_anthropic_format.validate(),
        "anthropic native backend should reject openai target format",
        "must have Anthropic format",
    )?;

    let mut empty_multi = minimal_openai_config()?;
    empty_multi.backends.insert(
        BackendId::from_static("primary-backend"),
        BackendConfig::MultiLlm(MultiLlmBackendConfig {
            targets: Vec::new(),
            default_target: None,
        }),
    );
    assert_invalid(
        empty_multi.validate(),
        "multi_llm without targets should fail",
        "requires at least one target",
    )?;

    let mut default_outside_target_list = minimal_openai_config()?;
    default_outside_target_list.backends.insert(
        BackendId::from_static("primary-backend"),
        BackendConfig::MultiLlm(MultiLlmBackendConfig {
            targets: vec![LlmTargetId::from_static("primary")],
            default_target: Some(LlmTargetId::from_static("missing")),
        }),
    );
    assert_invalid(
        default_outside_target_list.validate(),
        "multi_llm default target outside target list should fail",
        "not in its target list",
    )?;

    let mut missing_inner = minimal_openai_config()?;
    missing_inner.backends.insert(
        BackendId::from_static("primary-backend"),
        BackendConfig::Stats(StatsLlmBackendConfig::new(BackendId::from_static(
            "missing",
        ))),
    );
    assert_invalid(
        missing_inner.validate(),
        "stats backend missing inner backend should fail",
        "references unknown backend missing",
    )?;

    let mut cycle = minimal_openai_config()?;
    cycle.backends.insert(
        BackendId::from_static("primary-backend"),
        BackendConfig::Stats(StatsLlmBackendConfig::new(BackendId::from_static(
            "primary-backend",
        ))),
    );
    assert_invalid(
        cycle.validate(),
        "stats backend cycle should fail",
        "backend reference cycle",
    )
}

// Mixed native backend formats should build when declared target formats match.
#[test]
fn config_builds_multi_llm_for_declared_native_backend_formats() -> TestResult {
    let openai = openai_target("openai", "openai-model", "https://openai.example.test/v1")?;
    let anthropic = anthropic_target(
        "anthropic",
        "anthropic-model",
        "https://anthropic.example.test",
    )?;
    let router_id = BackendId::from_static("router");
    let config = SwitchyardConfig {
        components: ComponentCatalog {
            targets: target_map([openai.clone(), anthropic.clone()]),
            ..ComponentCatalog::default()
        },
        backends: BTreeMap::from([(
            router_id.clone(),
            BackendConfig::MultiLlm(MultiLlmBackendConfig::new([
                openai.id.clone(),
                anthropic.id.clone(),
            ])),
        )]),
        routes: BTreeMap::from([(
            ModelId::from_static("native-profile"),
            RouteConfig::new(router_id),
        )]),
    };

    config.build()?;
    Ok(())
}
