// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for typed central component config and route construction.

mod support;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::json;
use switchyard_components::{
    BackendConfig, BuildResources, ComponentCatalog, MiddlewareConfig, MultiLlmBackendConfig,
    PipelineConfig, RandomRoutingDecision, RandomRoutingRequestProcessorConfig,
    RequestProcessorConfig, ResponseProcessorConfig, RouteConfig, StatsLlmBackendConfig,
    StatsRequestProcessorConfig, StatsResponseProcessorConfig, SwitchyardConfig, SwitchyardTable,
};
use switchyard_core::{
    BackendId, ChatRequest, ChatRequestType, ChatResponse, ComponentId, LlmBackend, LlmTargetId,
    ModelId, ProxyContext, RequestProcessor, ResponseProcessor, Result, Switchyard,
    SwitchyardError,
};

use support::config::{
    assert_invalid, error_from, expose_target, minimal_openai_config, openai_target,
    primary_route_mut, target_map, TestResult,
};
use support::SequenceServer;

// Guards the default: configured targets are not public server routes.
#[test]
fn config_does_not_publish_targets_unless_exposed() -> TestResult {
    let config = minimal_openai_config()?;
    let table = config.build()?;

    assert_eq!(table.len(), 1);
    assert!(table.contains(&ModelId::from_static("primary-profile")));
    assert!(!table.contains(&ModelId::from_static("primary")));
    assert!(!table.contains(&ModelId::from_static("primary-model")));
    Ok(())
}

// Shared config definitions should become shared runtime objects, not per-route rebuilds.
#[test]
fn config_build_reuses_shared_processors_and_backends_across_routes() -> TestResult {
    let mut config = minimal_openai_config()?;
    let stats_in_id = ComponentId::from_static("stats_in");
    let stats_out_id = ComponentId::from_static("stats_out");
    let backend_id = BackendId::from_static("primary-backend");
    config.components.request_processors.insert(
        stats_in_id.clone(),
        RequestProcessorConfig::Stats(StatsRequestProcessorConfig::default()),
    );
    config.components.response_processors.insert(
        stats_out_id.clone(),
        ResponseProcessorConfig::Stats(StatsResponseProcessorConfig::default()),
    );
    let pipeline = PipelineConfig::new([stats_in_id.clone()], [stats_out_id.clone()]);
    primary_route_mut(&mut config)?.pipeline = pipeline.clone();
    config.routes.insert(
        ModelId::from_static("secondary-profile"),
        RouteConfig::with_pipeline(backend_id, pipeline),
    );

    let table = config.build()?;
    let primary = table.get(&ModelId::from_static("primary-profile"))?;
    let secondary = table.get(&ModelId::from_static("secondary-profile"))?;

    assert!(Arc::ptr_eq(primary.backend(), secondary.backend()));
    assert!(Arc::ptr_eq(
        &primary.request_pipeline().processors()[0],
        &secondary.request_pipeline().processors()[0],
    ));
    assert!(Arc::ptr_eq(
        &primary.response_pipeline().processors()[0],
        &secondary.response_pipeline().processors()[0],
    ));
    Ok(())
}

// Exposed target ID and model-name aliases should point at one runtime route.
#[test]
fn exposed_target_aliases_share_one_runtime_route() -> TestResult {
    let mut config = minimal_openai_config()?;
    expose_target(&mut config, "primary")?;

    let table = config.build()?;
    let target_alias = table.get(&ModelId::from_static("primary"))?;
    let model_alias = table.get(&ModelId::from_static("primary-model"))?;

    assert!(std::ptr::eq(target_alias, model_alias));
    Ok(())
}

// Covers a full table with routed profiles, direct profiles, exposed targets, and shared stats.
#[tokio::test]
async fn config_builds_runnable_table_with_shared_components() -> TestResult {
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
                    "prompt_tokens": 9,
                    "completion_tokens": 2,
                    "total_tokens": 11
                }
            }),
        ),
        (
            200,
            json!({
                "id": "chatcmpl-direct-strong",
                "object": "chat.completion",
                "model": "strong-model",
                "choices": [],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 6,
                    "total_tokens": 11
                }
            }),
        ),
        (
            200,
            json!({
                "id": "chatcmpl-direct-weak",
                "object": "chat.completion",
                "model": "weak-model",
                "choices": [],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3
                }
            }),
        ),
    ])?;
    let base_url = format!("{}/v1", server.base_url());
    let strong = openai_target("strong", "strong-model", &base_url)?;
    let weak = openai_target("weak", "weak-model", &base_url)?;
    let route_id = ComponentId::from_static("route");
    let stats_in_id = ComponentId::from_static("stats_in");
    let stats_out_id = ComponentId::from_static("stats_out");
    let raw_router_id = BackendId::from_static("raw-router");
    let router_id = BackendId::from_static("router");
    let random_route = ModelId::from_static("random-profile");
    let direct_route = ModelId::from_static("direct-default");
    let mut targets = target_map([strong.clone(), weak.clone()]);
    // Direct target serving is explicit so this test opts both targets in.
    for target in targets.values_mut() {
        target.expose = true;
    }

    let config = SwitchyardConfig {
        components: ComponentCatalog::new(
            targets,
            BTreeMap::from([
                (
                    stats_in_id.clone(),
                    RequestProcessorConfig::Stats(StatsRequestProcessorConfig::default()),
                ),
                (
                    route_id.clone(),
                    RequestProcessorConfig::RandomRouting(RandomRoutingRequestProcessorConfig {
                        strong_target: strong.id.clone(),
                        weak_target: weak.id.clone(),
                        strong_probability: 1.0,
                        rng_seed: Some(7),
                    }),
                ),
            ]),
            BTreeMap::from([(
                stats_out_id.clone(),
                ResponseProcessorConfig::Stats(StatsResponseProcessorConfig::default()),
            )]),
        ),
        backends: BTreeMap::from([
            (
                raw_router_id.clone(),
                BackendConfig::MultiLlm(
                    MultiLlmBackendConfig::new([strong.id.clone(), weak.id.clone()])
                        .with_default_target(Some(weak.id.clone())),
                ),
            ),
            (
                router_id.clone(),
                BackendConfig::Stats(StatsLlmBackendConfig::new(raw_router_id)),
            ),
        ]),
        routes: BTreeMap::from([
            (
                random_route.clone(),
                RouteConfig::with_pipeline(
                    router_id.clone(),
                    PipelineConfig::new([stats_in_id.clone(), route_id], [stats_out_id.clone()]),
                ),
            ),
            (
                direct_route.clone(),
                RouteConfig::with_pipeline(
                    router_id,
                    PipelineConfig::new([stats_in_id], [stats_out_id]),
                ),
            ),
        ]),
    };
    let table = config.build()?;

    // Two named routes plus each exposed target ID and target model.
    assert_eq!(table.len(), 6);
    assert!(table.contains(&random_route));
    assert!(table.contains(&direct_route));
    assert!(table.contains(&ModelId::from_static("strong")));
    assert!(table.contains(&ModelId::from_static("weak")));
    assert!(table.contains(&ModelId::from_static("strong-model")));
    assert!(table.contains(&ModelId::from_static("weak-model")));
    assert_eq!(
        table
            .served_models()
            .into_iter()
            .map(|entry| entry.id)
            .collect::<Vec<_>>(),
        vec![
            direct_route.clone(),
            random_route.clone(),
            ModelId::from_static("strong"),
            ModelId::from_static("strong-model"),
            ModelId::from_static("weak"),
            ModelId::from_static("weak-model")
        ]
    );

    // The random route selects the strong target because the probability is 1.0.
    let routed = table
        .call(ChatRequest::openai_chat(json!({
            "model": "random-profile",
            "messages": [],
            "stream": false
        })))
        .await?;
    assert_eq!(
        routed.body().and_then(|body| body.get("model")),
        Some(&json!("strong-model"))
    );

    // The direct route falls back to the Multi-LLM default target.
    let direct = table
        .call(ChatRequest::openai_chat(json!({
            "model": "direct-default",
            "messages": [],
            "stream": false
        })))
        .await?;
    assert_eq!(
        direct.body().and_then(|body| body.get("model")),
        Some(&json!("weak-model"))
    );

    // The exposed target ID bypasses routing and calls the strong backend directly.
    let direct_target = table
        .call(ChatRequest::openai_chat(json!({
            "model": "strong",
            "messages": [],
            "stream": false
        })))
        .await?;
    assert_eq!(
        direct_target.body().and_then(|body| body.get("model")),
        Some(&json!("strong-model"))
    );

    // The exposed target model alias reaches the same direct target path.
    let direct_target_model = table
        .call(ChatRequest::openai_chat(json!({
            "model": "weak-model",
            "messages": [],
            "stream": false
        })))
        .await?;
    assert_eq!(
        direct_target_model
            .body()
            .and_then(|body| body.get("model")),
        Some(&json!("weak-model"))
    );

    // The upstream mock confirms the final model rewrite per call.
    let captured = server.captured()?;
    assert_eq!(captured.len(), 4);
    assert_eq!(captured[0].path, "/v1/chat/completions");
    assert_eq!(captured[0].body["model"], json!("strong-model"));
    assert_eq!(captured[1].path, "/v1/chat/completions");
    assert_eq!(captured[1].body["model"], json!("weak-model"));
    assert_eq!(captured[2].path, "/v1/chat/completions");
    assert_eq!(captured[2].body["model"], json!("strong-model"));
    assert_eq!(captured[3].path, "/v1/chat/completions");
    assert_eq!(captured[3].body["model"], json!("weak-model"));

    // Stats should aggregate named routes and direct target routes together.
    let snapshot = table.resources().stats_accumulator().snapshot()?;
    assert_eq!(snapshot.total_requests, 4);
    assert_eq!(snapshot.total_tokens.prompt, 18);
    assert_eq!(snapshot.total_tokens.completion, 14);
    assert_eq!(snapshot.routing_overhead.count, 4);
    let strong_stats = snapshot
        .models
        .get("strong-model")
        .ok_or_else(|| SwitchyardError::Other("strong model stats missing".to_string()))?;
    assert_eq!(strong_stats.calls, 2);
    assert_eq!(strong_stats.model_call_latency.count, 2);
    let weak_stats = snapshot
        .models
        .get("weak-model")
        .ok_or_else(|| SwitchyardError::Other("weak model stats missing".to_string()))?;
    assert_eq!(weak_stats.calls, 2);
    assert_eq!(weak_stats.model_call_latency.count, 2);
    Ok(())
}

// Ensures JSON config deserializes into a runnable multi-route table.
#[tokio::test]
async fn structured_config_deserializes_and_runs_multi_route_table() -> TestResult {
    let server = SequenceServer::json(vec![
        (
            200,
            json!({
                "id": "chatcmpl-weak",
                "object": "chat.completion",
                "model": "weak-model",
                "choices": [],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 2,
                    "total_tokens": 11
                }
            }),
        ),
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
    ])?;
    let base_url = format!("{}/v1", server.base_url());

    let config: SwitchyardConfig = serde_json::from_value(json!({
        "route": {
            "direct-default": {
                "backend": "router",
                "request_pipeline": ["stats_in"],
                "response_pipeline": ["stats_out"]
            },
            "random-profile": {
                "backend": "router",
                "request_pipeline": ["stats_in", "route"],
                "response_pipeline": ["stats_out"]
            }
        },
        "target": {
            "strong": {
                "model": "strong-model",
                "format": "openai",
                "base_url": base_url,
                "api_key": "test-key",
                "timeout_secs": 5.0
            },
            "weak": {
                "model": "weak-model",
                "format": "openai",
                "base_url": base_url,
                "api_key": "test-key",
                "timeout_secs": 5.0
            }
        },
        "request_processors": {
            "stats_in": {"type": "stats"},
            "route": {
                "type": "random_routing",
                "strong_target": "strong",
                "weak_target": "weak",
                "strong_probability": 1.0,
                "rng_seed": 99
            }
        },
        "response_processors": {
            "stats_out": {"type": "stats"}
        },
        "backends": {
            "router": {
                "type": "multi_llm",
                "targets": ["strong", "weak"],
                "default_target": "weak"
            }
        }
    }))?;
    let resources = BuildResources::new();
    let table = config.build_with_resources(&resources)?;

    let direct = table
        .call(ChatRequest::openai_chat(json!({
            "model": "direct-default",
            "messages": [],
            "stream": false
        })))
        .await?;
    assert_eq!(
        direct.body().and_then(|body| body.get("model")),
        Some(&json!("weak-model"))
    );

    let routed = table
        .call(ChatRequest::openai_chat(json!({
            "model": "random-profile",
            "messages": [],
            "stream": false
        })))
        .await?;
    assert_eq!(
        routed.body().and_then(|body| body.get("model")),
        Some(&json!("strong-model"))
    );

    let captured = server.captured()?;
    assert_eq!(captured[0].body["model"], json!("weak-model"));
    assert_eq!(captured[1].body["model"], json!("strong-model"));

    let snapshot = table.resources().stats_accumulator().snapshot()?;
    assert_eq!(snapshot.total_tokens.prompt, 12);
    assert_eq!(snapshot.total_tokens.completion, 6);
    Ok(())
}

// Verifies shared endpoint definitions can be reused and selectively overridden.
#[tokio::test]
async fn shared_endpoint_definitions_are_reused_and_can_be_overridden_per_target() -> TestResult {
    let server = SequenceServer::json(vec![
        (
            200,
            json!({
                "id": "chatcmpl-strong",
                "object": "chat.completion",
                "model": "strong-model",
                "choices": [],
            }),
        ),
        (
            200,
            json!({
                "id": "chatcmpl-weak",
                "object": "chat.completion",
                "model": "weak-model",
                "choices": [],
            }),
        ),
    ])?;
    let base_url = format!("{}/v1", server.base_url());

    let config: SwitchyardConfig = serde_json::from_value(json!({
        "route": {
            "direct-strong": {"backend": "strong-backend"},
            "direct-weak": {"backend": "weak-backend"}
        },
        "endpoint": {
            "shared-openai": {
                "base_url": base_url,
                "api_key": "shared-key",
                "timeout_secs": 5.0
            }
        },
        "target": {
            "strong": {
                "model": "strong-model",
                "format": "openai",
                "endpoint": "shared-openai"
            },
            "weak": {
                "model": "weak-model",
                "format": "openai",
                "endpoint": "shared-openai",
                "api_key": "weak-key"
            }
        },
        "backends": {
            "strong-backend": {"type": "openai_native", "target": "strong"},
            "weak-backend": {"type": "openai_native", "target": "weak"}
        }
    }))?;
    let table = config.build()?;

    table
        .call(ChatRequest::openai_chat(json!({
            "model": "direct-strong",
            "messages": [],
            "stream": false
        })))
        .await?;
    table
        .call(ChatRequest::openai_chat(json!({
            "model": "direct-weak",
            "messages": [],
            "stream": false
        })))
        .await?;

    let captured = server.captured()?;
    assert_eq!(captured[0].path, "/v1/chat/completions");
    assert_eq!(captured[0].body["model"], json!("strong-model"));
    assert_eq!(
        captured[0].header("authorization"),
        Some("Bearer shared-key")
    );
    assert_eq!(captured[1].path, "/v1/chat/completions");
    assert_eq!(captured[1].body["model"], json!("weak-model"));
    assert_eq!(captured[1].header("authorization"), Some("Bearer weak-key"));
    Ok(())
}

// Builds pipelines without a backend so pipeline-only config remains useful.
#[tokio::test]
async fn middleware_config_builds_pipelines_without_backend() -> TestResult {
    let strong = openai_target("strong", "strong-model", "https://example.test/v1")?;
    let weak = openai_target("weak", "weak-model", "https://example.test/v1")?;
    let route_id = ComponentId::from_static("route");
    let stats_in_id = ComponentId::from_static("stats_in");
    let stats_out_id = ComponentId::from_static("stats_out");

    let config = MiddlewareConfig::new(
        ComponentCatalog::new(
            target_map([strong.clone(), weak.clone()]),
            BTreeMap::from([
                (
                    stats_in_id.clone(),
                    RequestProcessorConfig::Stats(StatsRequestProcessorConfig::default()),
                ),
                (
                    route_id.clone(),
                    RequestProcessorConfig::RandomRouting(RandomRoutingRequestProcessorConfig {
                        strong_target: strong.id.clone(),
                        weak_target: weak.id.clone(),
                        strong_probability: 0.0,
                        rng_seed: Some(99),
                    }),
                ),
            ]),
            BTreeMap::from([(
                stats_out_id.clone(),
                ResponseProcessorConfig::Stats(StatsResponseProcessorConfig::default()),
            )]),
        ),
        PipelineConfig::new([stats_in_id, route_id], [stats_out_id]),
    );

    let resources = BuildResources::new();
    let pipelines = config.build_with_resources(&resources)?;

    assert_eq!(pipelines.request_pipeline.processors().len(), 2);
    assert_eq!(pipelines.response_pipeline.processors().len(), 1);

    let mut ctx = ProxyContext::default();
    let routed: ChatRequest = pipelines
        .request_pipeline
        .process(
            &mut ctx,
            ChatRequest::openai_chat(json!({
                "model": "client-model",
                "messages": [],
                "stream": false
            })),
        )
        .await?;

    assert_eq!(routed.model(), Some("weak-model"));
    assert_eq!(
        ctx.selected_target(),
        Some(&LlmTargetId::from_static("weak"))
    );
    let decision = ctx
        .get::<RandomRoutingDecision>()
        .ok_or_else(|| SwitchyardError::Other("random routing decision missing".to_string()))?;
    assert_eq!(decision.original_model.as_deref(), Some("client-model"));

    let processed = pipelines
        .response_pipeline
        .process(
            &mut ctx,
            ChatResponse::openai_completion(json!({
                "id": "chatcmpl-test",
                "choices": [],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 8,
                    "total_tokens": 13
                }
            })),
        )
        .await?;
    assert!(matches!(processed, ChatResponse::OpenAiCompletion(_)));

    let snapshot = resources.stats_accumulator().snapshot()?;
    assert_eq!(snapshot.total_tokens.prompt, 5);
    assert_eq!(snapshot.total_tokens.completion, 8);
    Ok(())
}

// Verifies table dispatch fails cleanly when request model routing is impossible.
#[tokio::test]
async fn switchyard_table_dispatch_rejects_missing_and_unknown_models() -> TestResult {
    let table = minimal_openai_config()?.build()?;

    assert_invalid(
        table
            .call(ChatRequest::openai_chat(json!({
                "messages": [],
                "stream": false
            })))
            .await,
        "request without model should fail",
        "request model is required",
    )?;

    let error = error_from(
        table
            .call(ChatRequest::openai_chat(json!({
                "model": "unknown-profile",
                "messages": [],
                "stream": false
            })))
            .await,
        "unknown model should fail",
    );
    assert!(matches!(error, SwitchyardError::ModelNotFound { .. }));
    Ok(())
}

// Verifies startup rollback and reverse shutdown ordering for route tables.
#[tokio::test]
async fn switchyard_table_lifecycle_rolls_back_and_shuts_down_in_reverse_order() -> TestResult {
    let startup_log = Arc::new(Mutex::new(Vec::new()));
    let mut startup_table = SwitchyardTable::new();
    startup_table.insert(
        ModelId::from_static("first"),
        lifecycle_chain("first", startup_log.clone(), false, false),
    )?;
    startup_table.insert(
        ModelId::from_static("second"),
        lifecycle_chain("second", startup_log.clone(), true, false),
    )?;

    let error = error_from(
        startup_table.startup().await,
        "table startup should surface the failing route",
    );
    assert!(error.to_string().contains("startup failed for second"));
    assert_eq!(
        startup_log.lock().clone(),
        vec![
            "start:first".to_string(),
            "start:second".to_string(),
            "shutdown:first".to_string(),
        ]
    );

    let shutdown_log = Arc::new(Mutex::new(Vec::new()));
    let mut shutdown_table = SwitchyardTable::new();
    shutdown_table.insert(
        ModelId::from_static("first"),
        lifecycle_chain("first", shutdown_log.clone(), false, true),
    )?;
    shutdown_table.insert(
        ModelId::from_static("second"),
        lifecycle_chain("second", shutdown_log.clone(), false, false),
    )?;

    let error = error_from(
        shutdown_table.shutdown().await,
        "table shutdown should preserve the first shutdown error",
    );
    assert!(error.to_string().contains("shutdown failed for first"));
    assert_eq!(
        shutdown_log.lock().clone(),
        vec!["shutdown:second".to_string(), "shutdown:first".to_string()]
    );
    Ok(())
}

// Shared objects in different route runtimes must start and stop exactly once.
#[tokio::test]
async fn switchyard_table_lifecycle_deduplicates_shared_runtime_objects() -> TestResult {
    let counts = Arc::new(LifecycleCounts::default());
    let request_processor: Arc<dyn RequestProcessor> = Arc::new(CountingRequestProcessor {
        counts: counts.clone(),
        fail_startup: false,
    });
    let backend: Arc<dyn LlmBackend> = Arc::new(CountingBackend {
        counts: counts.clone(),
        fail_startup: false,
    });
    let response_processor: Arc<dyn ResponseProcessor> = Arc::new(CountingResponseProcessor {
        counts: counts.clone(),
        fail_startup: false,
    });

    let mut table = SwitchyardTable::new();
    table.insert(
        ModelId::from_static("first"),
        Switchyard::new(
            [request_processor.clone()],
            backend.clone(),
            [response_processor.clone()],
        ),
    )?;
    table.insert(
        ModelId::from_static("second"),
        Switchyard::new([request_processor], backend, [response_processor]),
    )?;

    table.startup().await?;
    table.shutdown().await?;

    assert_eq!(counts.request_startup.load(Ordering::SeqCst), 1);
    assert_eq!(counts.backend_startup.load(Ordering::SeqCst), 1);
    assert_eq!(counts.response_startup.load(Ordering::SeqCst), 1);
    assert_eq!(counts.response_shutdown.load(Ordering::SeqCst), 1);
    assert_eq!(counts.backend_shutdown.load(Ordering::SeqCst), 1);
    assert_eq!(counts.request_shutdown.load(Ordering::SeqCst), 1);
    Ok(())
}

// Shared startup rollback should also de-duplicate shutdown work after failures.
#[tokio::test]
async fn switchyard_table_lifecycle_rolls_back_shared_objects_once_on_failure() -> TestResult {
    let counts = Arc::new(LifecycleCounts::default());
    let request_processor: Arc<dyn RequestProcessor> = Arc::new(CountingRequestProcessor {
        counts: counts.clone(),
        fail_startup: false,
    });
    let backend: Arc<dyn LlmBackend> = Arc::new(CountingBackend {
        counts: counts.clone(),
        fail_startup: false,
    });
    let response_processor: Arc<dyn ResponseProcessor> = Arc::new(CountingResponseProcessor {
        counts: counts.clone(),
        fail_startup: true,
    });

    let mut table = SwitchyardTable::new();
    table.insert(
        ModelId::from_static("first"),
        Switchyard::new(
            [request_processor.clone()],
            backend.clone(),
            [response_processor.clone()],
        ),
    )?;
    table.insert(
        ModelId::from_static("second"),
        Switchyard::new([request_processor], backend, [response_processor]),
    )?;

    let error = error_from(table.startup().await, "shared response startup should fail");
    assert!(error.to_string().contains("response startup failed"));
    assert_eq!(counts.request_startup.load(Ordering::SeqCst), 1);
    assert_eq!(counts.backend_startup.load(Ordering::SeqCst), 1);
    assert_eq!(counts.response_startup.load(Ordering::SeqCst), 1);
    assert_eq!(counts.response_shutdown.load(Ordering::SeqCst), 0);
    assert_eq!(counts.backend_shutdown.load(Ordering::SeqCst), 1);
    assert_eq!(counts.request_shutdown.load(Ordering::SeqCst), 1);
    Ok(())
}

// Builds a one-backend chain whose lifecycle behavior is controlled by flags.
fn lifecycle_chain(
    name: &'static str,
    log: Arc<Mutex<Vec<String>>>,
    fail_startup: bool,
    fail_shutdown: bool,
) -> Switchyard {
    let backend: Arc<dyn LlmBackend> = Arc::new(LifecycleBackend {
        name,
        log,
        fail_startup,
        fail_shutdown,
    });
    Switchyard::builder().backend(backend).build()
}

// Backend stub used to observe startup and shutdown ordering.
struct LifecycleBackend {
    name: &'static str,
    log: Arc<Mutex<Vec<String>>>,
    fail_startup: bool,
    fail_shutdown: bool,
}

// Shared counters for table lifecycle de-duplication tests.
#[derive(Default)]
struct LifecycleCounts {
    request_startup: AtomicUsize,
    request_shutdown: AtomicUsize,
    backend_startup: AtomicUsize,
    backend_shutdown: AtomicUsize,
    response_startup: AtomicUsize,
    response_shutdown: AtomicUsize,
}

struct CountingRequestProcessor {
    counts: Arc<LifecycleCounts>,
    fail_startup: bool,
}

#[async_trait]
impl RequestProcessor for CountingRequestProcessor {
    async fn process(&self, _ctx: &mut ProxyContext, request: ChatRequest) -> Result<ChatRequest> {
        Ok(request)
    }

    async fn startup(&self) -> Result<()> {
        self.counts.request_startup.fetch_add(1, Ordering::SeqCst);
        if self.fail_startup {
            return Err(SwitchyardError::Other("request startup failed".to_string()));
        }
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        self.counts.request_shutdown.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct CountingBackend {
    counts: Arc<LifecycleCounts>,
    fail_startup: bool,
}

#[async_trait]
impl LlmBackend for CountingBackend {
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &[ChatRequestType::OpenAiChat]
    }

    async fn call(&self, _ctx: &mut ProxyContext, _request: &ChatRequest) -> Result<ChatResponse> {
        Ok(ChatResponse::openai_completion(json!({
            "id": "chatcmpl-counting",
            "choices": []
        })))
    }

    async fn startup(&self) -> Result<()> {
        self.counts.backend_startup.fetch_add(1, Ordering::SeqCst);
        if self.fail_startup {
            return Err(SwitchyardError::Other("backend startup failed".to_string()));
        }
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        self.counts.backend_shutdown.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct CountingResponseProcessor {
    counts: Arc<LifecycleCounts>,
    fail_startup: bool,
}

#[async_trait]
impl ResponseProcessor for CountingResponseProcessor {
    async fn process(
        &self,
        _ctx: &mut ProxyContext,
        response: ChatResponse,
    ) -> Result<ChatResponse> {
        Ok(response)
    }

    async fn startup(&self) -> Result<()> {
        self.counts.response_startup.fetch_add(1, Ordering::SeqCst);
        if self.fail_startup {
            return Err(SwitchyardError::Other(
                "response startup failed".to_string(),
            ));
        }
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        self.counts.response_shutdown.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[async_trait]
impl LlmBackend for LifecycleBackend {
    // The test backend only accepts OpenAI chat requests.
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &[ChatRequestType::OpenAiChat]
    }

    // The call path is intentionally successful; lifecycle methods own failures.
    async fn call(&self, _ctx: &mut ProxyContext, _request: &ChatRequest) -> Result<ChatResponse> {
        Ok(ChatResponse::openai_completion(json!({
            "id": format!("chatcmpl-{}", self.name),
            "choices": []
        })))
    }

    // Records startup and optionally fails for rollback coverage.
    async fn startup(&self) -> Result<()> {
        self.log.lock().push(format!("start:{}", self.name));
        if self.fail_startup {
            return Err(SwitchyardError::Other(format!(
                "startup failed for {}",
                self.name
            )));
        }
        Ok(())
    }

    // Records shutdown and optionally fails for first-error coverage.
    async fn shutdown(&self) -> Result<()> {
        self.log.lock().push(format!("shutdown:{}", self.name));
        if self.fail_shutdown {
            return Err(SwitchyardError::Other(format!(
                "shutdown failed for {}",
                self.name
            )));
        }
        Ok(())
    }
}
