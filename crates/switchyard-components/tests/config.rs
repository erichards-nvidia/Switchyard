// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for typed central component config and chain construction.

mod support;

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::json;
use switchyard_components::{
    BackendConfig, BuildResources, ChainConfig, ComponentCatalog, MiddlewareConfig,
    MultiLlmBackendConfig, PipelineConfig, RandomRoutingDecision,
    RandomRoutingRequestProcessorConfig, RequestProcessorConfig, ResponseProcessorConfig,
    StatsLlmBackendConfig, StatsRequestProcessorConfig, StatsResponseProcessorConfig,
    SwitchyardConfig, SwitchyardTable,
};
use switchyard_core::{
    BackendId, ChatRequest, ChatRequestType, ChatResponse, ComponentId, LlmBackend, LlmTargetId,
    ModelId, ProxyContext, Result, Switchyard, SwitchyardError,
};

use support::config::{
    assert_invalid, error_from, minimal_openai_config, openai_target, target_map, TestResult,
};
use support::SequenceServer;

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
    ])?;
    let base_url = format!("{}/v1", server.base_url());
    let strong = openai_target("strong", "strong-model", &base_url)?;
    let weak = openai_target("weak", "weak-model", &base_url)?;
    let route_id = ComponentId::from_static("route");
    let stats_in_id = ComponentId::from_static("stats_in");
    let stats_out_id = ComponentId::from_static("stats_out");
    let raw_router_id = BackendId::from_static("raw-router");
    let router_id = BackendId::from_static("router");
    let random_chain = ModelId::from_static("random-profile");
    let direct_chain = ModelId::from_static("direct-default");

    let config = SwitchyardConfig {
        components: ComponentCatalog::new(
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
        chains: BTreeMap::from([
            (
                random_chain.clone(),
                ChainConfig::with_pipeline(
                    router_id.clone(),
                    PipelineConfig::new([stats_in_id.clone(), route_id], [stats_out_id.clone()]),
                ),
            ),
            (
                direct_chain.clone(),
                ChainConfig::with_pipeline(
                    router_id,
                    PipelineConfig::new([stats_in_id], [stats_out_id]),
                ),
            ),
        ]),
    };
    let table = config.build()?;

    assert_eq!(table.len(), 2);
    assert!(table.contains(&random_chain));
    assert!(table.contains(&direct_chain));
    assert_eq!(
        table
            .model_entries()
            .iter()
            .map(|entry| entry.model_id.clone())
            .collect::<Vec<_>>(),
        vec![direct_chain.clone(), random_chain.clone()]
    );
    assert!(table
        .model_entries()
        .iter()
        .all(|entry| entry.factory_id.is_none()));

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

    let captured = server.captured()?;
    assert_eq!(captured.len(), 2);
    assert_eq!(captured[0].path, "/v1/chat/completions");
    assert_eq!(captured[0].body["model"], json!("strong-model"));
    assert_eq!(captured[1].path, "/v1/chat/completions");
    assert_eq!(captured[1].body["model"], json!("weak-model"));

    let snapshot = table.resources().stats_accumulator().snapshot()?;
    assert_eq!(snapshot.total_requests, 2);
    assert_eq!(snapshot.total_tokens.prompt, 12);
    assert_eq!(snapshot.total_tokens.completion, 6);
    assert_eq!(snapshot.routing_overhead.count, 2);
    let strong_stats = snapshot
        .models
        .get("strong-model")
        .ok_or_else(|| SwitchyardError::Other("strong model stats missing".to_string()))?;
    assert_eq!(strong_stats.calls, 1);
    assert_eq!(strong_stats.model_call_latency.count, 1);
    let weak_stats = snapshot
        .models
        .get("weak-model")
        .ok_or_else(|| SwitchyardError::Other("weak model stats missing".to_string()))?;
    assert_eq!(weak_stats.calls, 1);
    assert_eq!(weak_stats.model_call_latency.count, 1);
    Ok(())
}

#[tokio::test]
async fn structured_config_deserializes_and_runs_multi_chain_table() -> TestResult {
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
        "chain": {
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
        "targets": {
            "strong": {
                "id": "strong",
                "model": "strong-model",
                "format": "openai",
                "endpoint": {
                    "base_url": base_url,
                    "api_key": "test-key",
                    "timeout_secs": 5.0
                }
            },
            "weak": {
                "id": "weak",
                "model": "weak-model",
                "format": "openai",
                "endpoint": {
                    "base_url": base_url,
                    "api_key": "test-key",
                    "timeout_secs": 5.0
                }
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

#[tokio::test]
async fn middleware_config_builds_bundle_without_backend() -> TestResult {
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
    let bundle = config.build_with_resources(&resources)?;

    assert_eq!(bundle.request_pipeline.processors().len(), 2);
    assert_eq!(bundle.response_pipeline.processors().len(), 1);
    assert!(bundle.model_entries.is_empty());

    let mut ctx = ProxyContext::default();
    let routed: ChatRequest = bundle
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
    assert_eq!(ctx.selected_model, Some(ModelId::from_static("weak-model")));
    assert_eq!(ctx.selected_target, Some(LlmTargetId::from_static("weak")));
    let decision = ctx
        .get::<RandomRoutingDecision>()
        .ok_or_else(|| SwitchyardError::Other("random routing decision missing".to_string()))?;
    assert_eq!(decision.original_model.as_deref(), Some("client-model"));

    let processed = bundle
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

#[tokio::test]
async fn switchyard_table_lifecycle_rolls_back_and_shuts_down_in_reverse_order() -> TestResult {
    let startup_log = Arc::new(Mutex::new(Vec::new()));
    let mut startup_table = SwitchyardTable::new();
    startup_table.insert(
        ModelId::from_static("first"),
        BackendId::from_static("first-backend"),
        lifecycle_chain("first", startup_log.clone(), false, false),
    )?;
    startup_table.insert(
        ModelId::from_static("second"),
        BackendId::from_static("second-backend"),
        lifecycle_chain("second", startup_log.clone(), true, false),
    )?;

    let error = error_from(
        startup_table.startup().await,
        "table startup should surface the failing chain",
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
        BackendId::from_static("first-backend"),
        lifecycle_chain("first", shutdown_log.clone(), false, true),
    )?;
    shutdown_table.insert(
        ModelId::from_static("second"),
        BackendId::from_static("second-backend"),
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

struct LifecycleBackend {
    name: &'static str,
    log: Arc<Mutex<Vec<String>>>,
    fail_startup: bool,
    fail_shutdown: bool,
}

#[async_trait]
impl LlmBackend for LifecycleBackend {
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &[ChatRequestType::OpenAiChat]
    }

    async fn call(&self, _ctx: &mut ProxyContext, _request: &ChatRequest) -> Result<ChatResponse> {
        Ok(ChatResponse::openai_completion(json!({
            "id": format!("chatcmpl-{}", self.name),
            "choices": []
        })))
    }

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
