// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request context and typed extension storage for chain components.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;

use crate::ids::{LlmTargetId, ModelId, RequestId};
use crate::types::ChatRequestType;

/// Mutable state shared across processors and the backend for one request.
#[derive(Default)]
pub struct ProxyContext {
    pub request_id: Option<RequestId>,
    pub inbound_format: Option<ChatRequestType>,
    pub selected_model: Option<ModelId>,
    pub selected_target: Option<LlmTargetId>,
    extensions: Extensions,
}

impl ProxyContext {
    /// Creates an empty request context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a context with a known request identifier.
    pub fn with_request_id(request_id: RequestId) -> Self {
        Self {
            request_id: Some(request_id),
            ..Self::default()
        }
    }

    /// Returns read-only access to typed extension values.
    pub fn extensions(&self) -> &Extensions {
        &self.extensions
    }

    /// Returns mutable access to typed extension values.
    pub fn extensions_mut(&mut self) -> &mut Extensions {
        &mut self.extensions
    }

    /// Inserts a typed extension, returning the previous value of the same type.
    pub fn insert<T>(&mut self, value: T) -> Option<T>
    where
        T: Send + Sync + 'static,
    {
        self.extensions.insert(value)
    }

    /// Gets an immutable typed extension by Rust type.
    pub fn get<T>(&self) -> Option<&T>
    where
        T: Send + Sync + 'static,
    {
        self.extensions.get()
    }

    /// Gets a mutable typed extension by Rust type.
    pub fn get_mut<T>(&mut self) -> Option<&mut T>
    where
        T: Send + Sync + 'static,
    {
        self.extensions.get_mut()
    }

    /// Removes a typed extension and returns it when present.
    pub fn remove<T>(&mut self) -> Option<T>
    where
        T: Send + Sync + 'static,
    {
        self.extensions.remove()
    }
}

impl fmt::Debug for ProxyContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProxyContext")
            .field("request_id", &self.request_id)
            .field("inbound_format", &self.inbound_format)
            .field("selected_model", &self.selected_model)
            .field("selected_target", &self.selected_target)
            .field("extensions_len", &self.extensions.len())
            .finish()
    }
}

/// Type-indexed storage used for cross-component request metadata.
#[derive(Default)]
pub struct Extensions {
    values: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
}

impl Extensions {
    /// Creates an empty extension map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores a value under its concrete Rust type.
    pub fn insert<T>(&mut self, value: T) -> Option<T>
    where
        T: Send + Sync + 'static,
    {
        self.values
            .insert(TypeId::of::<T>(), Box::new(value))
            .and_then(|previous| previous.downcast::<T>().ok())
            .map(|boxed| *boxed)
    }

    /// Gets a value by its concrete Rust type.
    pub fn get<T>(&self) -> Option<&T>
    where
        T: Send + Sync + 'static,
    {
        self.values
            .get(&TypeId::of::<T>())
            .and_then(|value| value.downcast_ref())
    }

    /// Gets a mutable value by its concrete Rust type.
    pub fn get_mut<T>(&mut self) -> Option<&mut T>
    where
        T: Send + Sync + 'static,
    {
        self.values
            .get_mut(&TypeId::of::<T>())
            .and_then(|value| value.downcast_mut())
    }

    /// Removes a value by its concrete Rust type.
    pub fn remove<T>(&mut self) -> Option<T>
    where
        T: Send + Sync + 'static,
    {
        self.values
            .remove(&TypeId::of::<T>())
            .and_then(|value| value.downcast::<T>().ok())
            .map(|boxed| *boxed)
    }

    /// Returns whether a value of type `T` is present.
    pub fn contains<T>(&self) -> bool
    where
        T: Send + Sync + 'static,
    {
        self.values.contains_key(&TypeId::of::<T>())
    }

    /// Returns the number of stored extension values.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns whether the extension map is empty.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl fmt::Debug for Extensions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Extensions")
            .field("len", &self.values.len())
            .finish()
    }
}
