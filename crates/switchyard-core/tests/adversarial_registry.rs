// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adversarial tests for model, backend, and factory registries.

mod support;

use std::sync::{Arc, Mutex, MutexGuard};

use serde::Deserialize;
use serde_json::json;
use support::{backend, EventLog};
use switchyard_core::{
    BackendId, BackendRegistry, ErasedFullChainFactory, ErasedMiddlewareFactory, FactoryId,
    FactoryRegistry, FullChainBundle, FullChainFactory, FullChainFactoryRegistry,
    JsonFullChainFactory, JsonMiddlewareFactory, MiddlewareBundle, MiddlewareFactory, ModelEntry,
    ModelId, ModelRegistry, RequestPipeline, ResponsePipeline, SwitchyardError,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>;

// Locks the shared call log and fails loudly if a previous panic poisoned it.
fn lock_calls(calls: &Mutex<Vec<String>>) -> MutexGuard<'_, Vec<String>> {
    match calls.lock() {
        Ok(calls) => calls,
        Err(_) => panic!("factory calls mutex poisoned"),
    }
}

#[derive(Deserialize)]
struct FixtureConfig {
    label: String,
}

struct CountingFactory {
    id: FactoryId,
    calls: Arc<Mutex<Vec<String>>>,
}

impl MiddlewareFactory<FixtureConfig> for CountingFactory {
    fn id(&self) -> &FactoryId {
        &self.id
    }

    fn build(&self, config: FixtureConfig) -> switchyard_core::Result<MiddlewareBundle> {
        lock_calls(&self.calls).push(config.label);
        Ok(MiddlewareBundle::empty())
    }
}

struct CountingFullChainFactory {
    id: FactoryId,
    calls: Arc<Mutex<Vec<String>>>,
    log: EventLog,
}

impl FullChainFactory<FixtureConfig> for CountingFullChainFactory {
    fn id(&self) -> &FactoryId {
        &self.id
    }

    fn build_full_chain(&self, config: FixtureConfig) -> switchyard_core::Result<FullChainBundle> {
        lock_calls(&self.calls).push(config.label.clone());
        Ok(FullChainBundle {
            middleware: MiddlewareBundle {
                request_pipeline: RequestPipeline::empty(),
                response_pipeline: ResponsePipeline::empty(),
                model_entries: vec![ModelEntry::new(
                    ModelId::new(format!("{}-model", config.label))?,
                    format!("{} Model", config.label),
                    self.id.clone(),
                    BackendId::from_static("full-chain-backend"),
                )],
            },
            backend: backend("backend", self.log.clone()),
        })
    }
}

// Builds a model entry with stable fixture IDs.
fn model_entry(model: &'static str, display_name: &'static str) -> ModelEntry {
    ModelEntry::new(
        ModelId::from_static(model),
        display_name,
        FactoryId::from_static("factory"),
        BackendId::from_static("backend"),
    )
}

// Verifies duplicate model registration fails without replacing the original.
#[test]
fn model_registry_rejects_duplicates_without_overwriting_the_original() -> TestResult {
    let mut registry = ModelRegistry::new();

    registry.register(model_entry("switchyard-model", "first"))?;
    let error = match registry.register(model_entry("switchyard-model", "second")) {
        Ok(_) => panic!("duplicate model registration should fail"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        SwitchyardError::DuplicateRegistration { kind: "model", .. }
    ));
    assert_eq!(
        registry
            .get(&ModelId::from_static("switchyard-model"))?
            .display_name,
        "first"
    );
    Ok(())
}

// Verifies missing model lookups surface a typed error.
#[test]
fn model_registry_missing_lookup_is_a_typed_error() {
    let registry = ModelRegistry::new();
    let error = match registry.get(&ModelId::from_static("missing-model")) {
        Ok(_) => panic!("missing model should fail"),
        Err(error) => error,
    };

    assert!(matches!(error, SwitchyardError::ModelNotFound { .. }));
}

// Verifies duplicate backend registration fails without replacing the original.
#[test]
fn backend_registry_rejects_duplicates_without_losing_the_first_backend() -> TestResult {
    let log = EventLog::default();
    let backend_id = BackendId::from_static("backend");
    let first = backend("first", log.clone());
    let second = backend("second", log);
    let mut registry = BackendRegistry::new();

    registry.register(backend_id.clone(), first.clone())?;
    let error = match registry.register(backend_id.clone(), second) {
        Ok(_) => panic!("duplicate backend registration should fail"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        SwitchyardError::DuplicateRegistration {
            kind: "backend",
            ..
        }
    ));
    let registered = registry.get(&backend_id)?;
    assert!(Arc::ptr_eq(&registered, &first));
    Ok(())
}

// Verifies missing backend lookups surface a typed error.
#[test]
fn backend_registry_missing_lookup_is_a_typed_error() {
    let registry = BackendRegistry::new();
    let error = match registry.get(&BackendId::from_static("missing-backend")) {
        Err(error) => error,
        Ok(_) => panic!("missing backend should fail"),
    };

    assert!(matches!(error, SwitchyardError::BackendNotFound { .. }));
}

// Verifies JSON factory adapters validate config before calling typed factories.
#[test]
fn factory_json_adapter_validates_before_calling_the_typed_factory() -> TestResult {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let factory = JsonMiddlewareFactory::new(CountingFactory {
        id: FactoryId::from_static("counting"),
        calls: calls.clone(),
    });

    factory.build_from_json(json!({"label": "ok"}))?;
    let error = match factory.build_from_json(json!({"label": 123})) {
        Err(error) => error,
        Ok(_) => panic!("invalid JSON config should fail before build"),
    };

    assert!(matches!(error, SwitchyardError::InvalidConfig(_)));
    assert_eq!(lock_calls(&calls).as_slice(), ["ok"]);
    Ok(())
}

// Verifies full-chain factories can be built dynamically and run end to end.
#[tokio::test]
async fn full_chain_factory_registry_builds_runnable_chain_from_json_lookup() -> TestResult {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let log = EventLog::default();
    let factory_id = FactoryId::from_static("full-chain-counting");
    let factory: Arc<dyn ErasedFullChainFactory> =
        Arc::new(JsonFullChainFactory::new(CountingFullChainFactory {
            id: factory_id.clone(),
            calls: calls.clone(),
            log: log.clone(),
        }));
    let mut registry = FullChainFactoryRegistry::new();

    registry.register(factory.clone())?;
    let bundle = registry
        .get(&factory_id)?
        .build_full_chain_from_json(json!({"label": "dynamic"}))?;
    assert_eq!(bundle.model_entries()[0].model_id.as_str(), "dynamic-model");
    assert_eq!(
        bundle.model_entries()[0].factory_id,
        Some(factory_id.clone())
    );

    bundle
        .into_switchyard()
        .call(switchyard_core::ChatRequest::openai_chat(json!({
            "model": "dynamic-model",
            "messages": [],
        })))
        .await?;

    let registered = registry.get(&factory_id)?;
    assert!(Arc::ptr_eq(&registered, &factory));
    assert_eq!(lock_calls(&calls).as_slice(), ["dynamic"]);
    assert_eq!(log.values(), ["call:backend"]);
    Ok(())
}

// Verifies duplicate middleware factory registration preserves the original factory.
#[test]
fn factory_registry_rejects_duplicates_and_preserves_the_original() -> TestResult {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let factory_id = FactoryId::from_static("counting");
    let first: Arc<dyn ErasedMiddlewareFactory> =
        Arc::new(JsonMiddlewareFactory::new(CountingFactory {
            id: factory_id.clone(),
            calls: calls.clone(),
        }));
    let second: Arc<dyn ErasedMiddlewareFactory> =
        Arc::new(JsonMiddlewareFactory::new(CountingFactory {
            id: factory_id.clone(),
            calls: calls.clone(),
        }));
    let mut registry = FactoryRegistry::new();

    registry.register(first.clone())?;
    let error = match registry.register(second) {
        Ok(_) => panic!("duplicate factory registration should fail"),
        Err(error) => error,
    };
    registry
        .get(&factory_id)?
        .build_from_json(json!({"label": "first"}))?;

    assert!(matches!(
        error,
        SwitchyardError::DuplicateRegistration {
            kind: "factory",
            ..
        }
    ));
    assert_eq!(lock_calls(&calls).as_slice(), ["first"]);
    let registered = registry.get(&factory_id)?;
    assert!(Arc::ptr_eq(&registered, &first));
    Ok(())
}

// Verifies missing factory lookups surface a typed error.
#[test]
fn factory_registry_missing_lookup_is_a_typed_error() {
    let registry = FactoryRegistry::new();
    let error = match registry.get(&FactoryId::from_static("missing-factory")) {
        Err(error) => error,
        Ok(_) => panic!("missing factory should fail"),
    };

    assert!(matches!(error, SwitchyardError::FactoryNotFound { .. }));
}

// Verifies only a full-chain bundle can become an executable Switchyard chain.
#[tokio::test]
async fn full_chain_bundle_can_convert_to_switchyard_but_middleware_bundle_stays_partial(
) -> TestResult {
    let log = EventLog::default();
    let bundle = FullChainBundle {
        middleware: MiddlewareBundle {
            request_pipeline: RequestPipeline::empty(),
            response_pipeline: ResponsePipeline::empty(),
            model_entries: vec![model_entry("bundle-model", "Bundle Model")],
        },
        backend: backend("backend", log.clone()),
    };

    let entries: Vec<_> = bundle
        .model_entries()
        .iter()
        .map(|entry| entry.model_id.as_str().to_string())
        .collect();
    let switchyard = bundle.into_switchyard();

    switchyard
        .call(switchyard_core::ChatRequest::openai_chat(json!({
            "model": "bundle-model",
            "messages": [],
        })))
        .await?;

    assert_eq!(entries, ["bundle-model"]);
    assert_eq!(log.values(), ["call:backend"]);
    Ok(())
}
