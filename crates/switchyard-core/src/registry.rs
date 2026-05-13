// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Registries for models, backends, and JSON-configured factories.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::bundle::{FullChainBundle, MiddlewareBundle};
use crate::error::{Result, SwitchyardError};
use crate::ids::{BackendId, FactoryId, ModelId};
use crate::model::ModelEntry;
use crate::roles::LlmBackend;

/// Typed factory that produces middleware from a strongly typed config.
pub trait MiddlewareFactory<C>: Send + Sync {
    /// Returns the stable factory identifier.
    fn id(&self) -> &FactoryId;

    /// Builds middleware from the typed config.
    fn build(&self, config: C) -> Result<MiddlewareBundle>;
}

/// Typed factory that produces a complete runnable chain.
pub trait FullChainFactory<C>: Send + Sync {
    /// Returns the stable factory identifier.
    fn id(&self) -> &FactoryId;

    /// Builds a full chain from the typed config.
    fn build_full_chain(&self, config: C) -> Result<FullChainBundle>;
}

/// Object-safe common surface for erased factories.
pub trait ErasedFactory: Send + Sync {
    /// Returns the stable factory identifier.
    fn id(&self) -> &FactoryId;
}

/// Object-safe middleware factory that accepts JSON config.
pub trait ErasedMiddlewareFactory: ErasedFactory {
    /// Deserializes JSON config and builds middleware.
    fn build_from_json(&self, config: Value) -> Result<MiddlewareBundle>;
}

/// Object-safe full-chain factory that accepts JSON config.
pub trait ErasedFullChainFactory: ErasedFactory {
    /// Deserializes JSON config and builds a complete chain.
    fn build_full_chain_from_json(&self, config: Value) -> Result<FullChainBundle>;
}

/// Adapter that erases a typed middleware factory behind JSON config.
pub struct JsonMiddlewareFactory<F, C> {
    factory: F,
    _config: PhantomData<fn() -> C>,
}

impl<F, C> JsonMiddlewareFactory<F, C> {
    /// Wraps a typed middleware factory for registry storage.
    pub fn new(factory: F) -> Self {
        Self {
            factory,
            _config: PhantomData,
        }
    }
}

impl<F, C> ErasedFactory for JsonMiddlewareFactory<F, C>
where
    F: MiddlewareFactory<C>,
{
    fn id(&self) -> &FactoryId {
        self.factory.id()
    }
}

impl<F, C> ErasedMiddlewareFactory for JsonMiddlewareFactory<F, C>
where
    F: MiddlewareFactory<C>,
    C: DeserializeOwned,
{
    fn build_from_json(&self, config: Value) -> Result<MiddlewareBundle> {
        build_from_json(config, |config| self.factory.build(config))
    }
}

/// Adapter that erases a typed full-chain factory behind JSON config.
pub struct JsonFullChainFactory<F, C> {
    factory: F,
    _config: PhantomData<fn() -> C>,
}

impl<F, C> JsonFullChainFactory<F, C> {
    /// Wraps a typed full-chain factory for registry storage.
    pub fn new(factory: F) -> Self {
        Self {
            factory,
            _config: PhantomData,
        }
    }
}

impl<F, C> ErasedFactory for JsonFullChainFactory<F, C>
where
    F: FullChainFactory<C>,
{
    fn id(&self) -> &FactoryId {
        self.factory.id()
    }
}

impl<F, C> ErasedFullChainFactory for JsonFullChainFactory<F, C>
where
    F: FullChainFactory<C>,
    C: DeserializeOwned,
{
    fn build_full_chain_from_json(&self, config: Value) -> Result<FullChainBundle> {
        build_from_json(config, |config| self.factory.build_full_chain(config))
    }
}

// Shared JSON deserialization helper for erased factory adapters.
fn build_from_json<C, O>(config: Value, build: impl FnOnce(C) -> Result<O>) -> Result<O>
where
    C: DeserializeOwned,
{
    let config = serde_json::from_value(config)
        .map_err(|error| SwitchyardError::InvalidConfig(error.to_string()))?;
    build(config)
}

/// In-memory model registry keyed by model ID.
#[derive(Default)]
pub struct ModelRegistry {
    models: HashMap<ModelId, ModelEntry>,
}

impl ModelRegistry {
    /// Creates an empty model registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers one model entry, rejecting duplicate IDs.
    pub fn register(&mut self, entry: ModelEntry) -> Result<()> {
        let model_id = entry.model_id.clone();
        if self.models.contains_key(&model_id) {
            return Err(SwitchyardError::DuplicateRegistration {
                kind: "model",
                id: model_id.to_string(),
            });
        }
        self.models.insert(model_id, entry);
        Ok(())
    }

    /// Looks up a model entry or returns a typed not-found error.
    pub fn get(&self, model_id: &ModelId) -> Result<&ModelEntry> {
        self.models
            .get(model_id)
            .ok_or_else(|| SwitchyardError::ModelNotFound {
                model: model_id.clone(),
            })
    }

    /// Returns whether the registry contains a model ID.
    pub fn contains(&self, model_id: &ModelId) -> bool {
        self.models.contains_key(model_id)
    }

    /// Iterates over registered model entries.
    pub fn iter(&self) -> impl Iterator<Item = (&ModelId, &ModelEntry)> {
        self.models.iter()
    }

    /// Returns the number of registered models.
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// Returns whether no models are registered.
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }
}

/// In-memory backend registry keyed by backend ID.
#[derive(Default)]
pub struct BackendRegistry {
    backends: HashMap<BackendId, Arc<dyn LlmBackend>>,
}

impl BackendRegistry {
    /// Creates an empty backend registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a backend, rejecting duplicate IDs.
    pub fn register(&mut self, backend_id: BackendId, backend: Arc<dyn LlmBackend>) -> Result<()> {
        if self.backends.contains_key(&backend_id) {
            return Err(SwitchyardError::DuplicateRegistration {
                kind: "backend",
                id: backend_id.to_string(),
            });
        }
        self.backends.insert(backend_id, backend);
        Ok(())
    }

    /// Looks up a backend or returns a typed not-found error.
    pub fn get(&self, backend_id: &BackendId) -> Result<Arc<dyn LlmBackend>> {
        self.backends
            .get(backend_id)
            .cloned()
            .ok_or_else(|| SwitchyardError::BackendNotFound {
                backend: backend_id.clone(),
            })
    }

    /// Returns whether the registry contains a backend ID.
    pub fn contains(&self, backend_id: &BackendId) -> bool {
        self.backends.contains_key(backend_id)
    }
}

/// Generic erased factory registry keyed by factory ID.
pub struct ErasedFactoryRegistry<F: ErasedFactory + ?Sized> {
    factories: HashMap<FactoryId, Arc<F>>,
}

impl<F: ErasedFactory + ?Sized> Default for ErasedFactoryRegistry<F> {
    fn default() -> Self {
        Self {
            factories: HashMap::new(),
        }
    }
}

impl<F: ErasedFactory + ?Sized> ErasedFactoryRegistry<F> {
    /// Creates an empty erased factory registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a factory, rejecting duplicate IDs.
    pub fn register(&mut self, factory: Arc<F>) -> Result<()> {
        let factory_id = factory.id().clone();
        if self.factories.contains_key(&factory_id) {
            return Err(SwitchyardError::DuplicateRegistration {
                kind: "factory",
                id: factory_id.to_string(),
            });
        }
        self.factories.insert(factory_id, factory);
        Ok(())
    }

    /// Looks up a factory or returns a typed not-found error.
    pub fn get(&self, factory_id: &FactoryId) -> Result<Arc<F>> {
        self.factories
            .get(factory_id)
            .cloned()
            .ok_or_else(|| SwitchyardError::FactoryNotFound {
                factory: factory_id.clone(),
            })
    }

    /// Returns whether the registry contains a factory ID.
    pub fn contains(&self, factory_id: &FactoryId) -> bool {
        self.factories.contains_key(factory_id)
    }
}

/// Registry type for middleware-only factories.
pub type FactoryRegistry = ErasedFactoryRegistry<dyn ErasedMiddlewareFactory>;
/// Registry type for complete-chain factories.
pub type FullChainFactoryRegistry = ErasedFactoryRegistry<dyn ErasedFullChainFactory>;
