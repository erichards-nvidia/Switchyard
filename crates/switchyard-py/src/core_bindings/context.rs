// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for Rust-owned request context values.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::class::basic::CompareOp;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use switchyard_core::{LlmTargetId, ModelId, ProxyContext, RequestId};

use crate::component_bindings::intake::request_metadata_from_mapping;

use super::request::{request_type_from_python, request_type_object};

#[derive(Default)]
struct MetadataStore {
    values: BTreeMap<String, Py<PyAny>>,
}

#[derive(Clone)]
pub(crate) struct PyProxyMetadataStore {
    inner: Arc<Mutex<MetadataStore>>,
}

#[pyclass(name = "ProxyMetadata")]
struct PyProxyMetadata {
    inner: Arc<Mutex<MetadataStore>>,
}

impl PyProxyMetadata {
    fn new() -> Self {
        Self::from_store(PyProxyMetadataStore::default())
    }

    fn from_store(store: PyProxyMetadataStore) -> Self {
        Self { inner: store.inner }
    }

    fn metadata_store(&self) -> PyProxyMetadataStore {
        PyProxyMetadataStore {
            inner: Arc::clone(&self.inner),
        }
    }

    fn from_mapping(py: Python<'_>, metadata: &Bound<'_, PyAny>) -> PyResult<Self> {
        let store = Self::new();
        store.update_from_mapping(py, metadata)?;
        Ok(store)
    }

    fn lock(&self) -> PyResult<MutexGuard<'_, MetadataStore>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("ProxyMetadata lock is poisoned"))
    }

    fn update_from_mapping(&self, py: Python<'_>, metadata: &Bound<'_, PyAny>) -> PyResult<()> {
        let entries = metadata_entries(py, metadata)?;
        let mut store = self.lock()?;
        store.values.extend(entries);
        Ok(())
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let entries = {
            let store = self.lock()?;
            store
                .values
                .iter()
                .map(|(key, value)| (key.clone(), value.clone_ref(py)))
                .collect::<Vec<_>>()
        };
        let dict = PyDict::new(py);
        for (key, value) in entries {
            dict.set_item(key, value)?;
        }
        Ok(dict.unbind())
    }
}

impl Default for PyProxyMetadataStore {
    fn default() -> Self {
        Self {
            inner: Arc::new(Mutex::new(MetadataStore::default())),
        }
    }
}

#[pymethods]
impl PyProxyMetadata {
    #[new]
    #[pyo3(signature = (metadata=None))]
    fn py_new(py: Python<'_>, metadata: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let store = Self::new();
        if let Some(metadata) = metadata {
            if !metadata.is_none() {
                store.update_from_mapping(py, metadata)?;
            }
        }
        Ok(store)
    }

    #[pyo3(signature = (key, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        key: &str,
        default: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let value = self
            .lock()?
            .values
            .get(key)
            .map(|value| value.clone_ref(py));
        match value {
            Some(value) => Ok(value),
            None => Ok(default
                .map(|value| value.clone().unbind())
                .unwrap_or_else(|| py.None())),
        }
    }

    #[pyo3(signature = (key, default=None))]
    fn setdefault(
        &self,
        py: Python<'_>,
        key: String,
        default: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let default = default
            .map(|value| value.clone().unbind())
            .unwrap_or_else(|| py.None());
        let mut store = self.lock()?;
        if let Some(value) = store.values.get(&key) {
            return Ok(value.clone_ref(py));
        }
        store.values.insert(key, default.clone_ref(py));
        Ok(default)
    }

    fn update(&self, py: Python<'_>, metadata: &Bound<'_, PyAny>) -> PyResult<()> {
        self.update_from_mapping(py, metadata)
    }

    fn copy(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.to_dict(py)
    }

    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.to_dict(py)?
            .bind(py)
            .call_method0("keys")
            .map(Bound::unbind)
    }

    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.to_dict(py)?
            .bind(py)
            .call_method0("values")
            .map(Bound::unbind)
    }

    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.to_dict(py)?
            .bind(py)
            .call_method0("items")
            .map(Bound::unbind)
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        self.lock()?
            .values
            .get(key)
            .map(|value| value.clone_ref(py))
            .ok_or_else(|| PyKeyError::new_err(key.to_string()))
    }

    fn __setitem__(&self, key: String, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.lock()?.values.insert(key, value.clone().unbind());
        Ok(())
    }

    fn __delitem__(&self, key: &str) -> PyResult<()> {
        self.lock()?
            .values
            .remove(key)
            .map(|_| ())
            .ok_or_else(|| PyKeyError::new_err(key.to_string()))
    }

    fn __contains__(&self, key: &str) -> PyResult<bool> {
        Ok(self.lock()?.values.contains_key(key))
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.lock()?.values.len())
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.keys(py)?
            .bind(py)
            .call_method0("__iter__")
            .map(Bound::unbind)
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        match op {
            CompareOp::Eq | CompareOp::Ne => {
                let equals = self
                    .to_dict(py)?
                    .bind(py)
                    .rich_compare(other, CompareOp::Eq)?
                    .extract::<bool>()?;
                let result = if matches!(op, CompareOp::Eq) {
                    equals
                } else {
                    !equals
                };
                Ok(PyBool::new(py, result).to_owned().unbind().into_any())
            }
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.to_dict(py)?.bind(py).repr()?.extract()
    }
}

fn metadata_entries(
    py: Python<'_>,
    metadata: &Bound<'_, PyAny>,
) -> PyResult<Vec<(String, Py<PyAny>)>> {
    let dict = PyDict::new(py);
    dict.call_method1("update", (metadata,))?;
    dict.iter()
        .map(|(key, value)| Ok((key.extract::<String>()?, value.clone().unbind())))
        .collect()
}

#[pyclass(name = "ProxyContext", skip_from_py_object)]
pub(crate) struct PyProxyContext {
    inner: Arc<Mutex<ProxyContext>>,
    in_use: Arc<AtomicBool>,
    metadata: Py<PyProxyMetadata>,
}

impl PyProxyContext {
    fn lock(&self) -> PyResult<MutexGuard<'_, ProxyContext>> {
        if self.in_use.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err(
                "ProxyContext is already borrowed by an async Rust component",
            ));
        }
        self.inner
            .lock()
            .map_err(|_| PyValueError::new_err("ProxyContext lock is poisoned"))
    }

    pub(crate) fn lease(&self) -> PyResult<PyProxyContextLease> {
        if self.in_use.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(
                "ProxyContext is already borrowed by an async Rust component",
            ));
        }
        let context = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyValueError::new_err("ProxyContext lock is poisoned"))?;
            std::mem::take(&mut *guard)
        };
        Ok(PyProxyContextLease {
            inner: Arc::clone(&self.inner),
            in_use: Arc::clone(&self.in_use),
            context: Some(context),
        })
    }

    pub(crate) fn from_core(py: Python<'_>, mut inner: ProxyContext) -> PyResult<Self> {
        let metadata_store = match inner.get::<PyProxyMetadataStore>() {
            Some(store) => store.clone(),
            None => {
                let store = PyProxyMetadataStore::default();
                inner.insert(store.clone());
                store
            }
        };
        let metadata = Py::new(py, PyProxyMetadata::from_store(metadata_store))?;
        Ok(Self {
            inner: Arc::new(Mutex::new(inner)),
            in_use: Arc::new(AtomicBool::new(false)),
            metadata,
        })
    }

    pub(crate) fn take_core(&self) -> PyResult<ProxyContext> {
        if self.in_use.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err(
                "ProxyContext is already borrowed by an async Rust component",
            ));
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("ProxyContext lock is poisoned"))?;
        let core = std::mem::take(&mut *guard);
        *guard = public_context_snapshot(&core);
        Ok(core)
    }

    pub(crate) fn insert_value<T>(&self, value: T) -> PyResult<()>
    where
        T: Send + Sync + 'static,
    {
        self.lock()?.insert(value);
        Ok(())
    }
}

pub(crate) struct PyProxyContextLease {
    inner: Arc<Mutex<ProxyContext>>,
    in_use: Arc<AtomicBool>,
    context: Option<ProxyContext>,
}

impl PyProxyContextLease {
    pub(crate) fn context_mut(&mut self) -> PyResult<&mut ProxyContext> {
        self.context
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("ProxyContext lease has already been restored"))
    }

    pub(crate) fn restore(mut self) -> PyResult<()> {
        if let Some(context) = self.context.take() {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyValueError::new_err("ProxyContext lock is poisoned"))?;
            *guard = context;
        }
        self.in_use.store(false, Ordering::Release);
        Ok(())
    }
}

fn public_context_snapshot(core: &ProxyContext) -> ProxyContext {
    // Keep this in sync with switchyard_core::ProxyContext public fields:
    // request_id, inbound_format, selected_model, selected_target.
    // Extensions are intentionally not cloned wholesale because many Rust-only
    // values are not cloneable; Python metadata is the public extension that
    // must survive when a Python component borrows the context.
    let mut snapshot = ProxyContext::default();
    snapshot.request_id = core.request_id.clone();
    snapshot.inbound_format = core.inbound_format;
    snapshot.selected_model = core.selected_model.clone();
    snapshot.selected_target = core.selected_target.clone();
    if let Some(metadata_store) = core.get::<PyProxyMetadataStore>() {
        snapshot.insert(metadata_store.clone());
    }
    snapshot
}

impl Drop for PyProxyContextLease {
    fn drop(&mut self) {
        if let Some(context) = self.context.take() {
            if let Ok(mut guard) = self.inner.lock() {
                *guard = context;
            }
        }
        self.in_use.store(false, Ordering::Release);
    }
}

#[pymethods]
impl PyProxyContext {
    #[new]
    #[pyo3(signature = (metadata=None, request_id=None))]
    fn new(
        py: Python<'_>,
        metadata: Option<&Bound<'_, PyAny>>,
        request_id: Option<String>,
    ) -> PyResult<Self> {
        let request_metadata = match metadata {
            Some(metadata) if !metadata.is_none() => request_metadata_from_mapping(py, metadata)?,
            _ => None,
        };
        let metadata = match metadata {
            Some(metadata) if !metadata.is_none() => {
                Py::new(py, PyProxyMetadata::from_mapping(py, metadata)?)?
            }
            _ => Py::new(py, PyProxyMetadata::new())?,
        };

        let request_id = request_id
            .map(RequestId::new)
            .transpose()
            .map_err(|error| {
                PyValueError::new_err(format!("invalid request_id for ProxyContext: {error}"))
            })?;

        let mut inner = ProxyContext::default();
        inner.request_id = request_id;
        let metadata_store = metadata.borrow(py).metadata_store();
        inner.insert(metadata_store);
        if let Some(request_metadata) = request_metadata {
            inner.insert(request_metadata);
        }

        Ok(Self {
            inner: Arc::new(Mutex::new(inner)),
            in_use: Arc::new(AtomicBool::new(false)),
            metadata,
        })
    }

    #[getter]
    fn metadata(&self, py: Python<'_>) -> Py<PyProxyMetadata> {
        self.metadata.clone_ref(py)
    }

    #[getter]
    fn request_id(&self) -> PyResult<Option<String>> {
        Ok(self
            .lock()?
            .request_id
            .as_ref()
            .map(|request_id| request_id.as_str().to_string()))
    }

    #[setter]
    fn set_request_id(&self, value: Option<String>) -> PyResult<()> {
        self.lock()?.request_id = value.map(RequestId::new).transpose().map_err(|error| {
            PyValueError::new_err(format!("invalid request_id for ProxyContext: {error}"))
        })?;
        Ok(())
    }

    #[getter]
    fn inbound_format(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.lock()?
            .inbound_format
            .map(|request_type| request_type_object(py, request_type))
            .transpose()
    }

    #[setter]
    fn set_inbound_format(&self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.lock()?.inbound_format = value
            .filter(|value| !value.is_none())
            .map(request_type_from_python)
            .transpose()?;
        Ok(())
    }

    #[getter]
    fn selected_model(&self) -> PyResult<Option<String>> {
        Ok(self
            .lock()?
            .selected_model
            .as_ref()
            .map(|model| model.as_str().to_string()))
    }

    #[setter]
    fn set_selected_model(&self, value: Option<String>) -> PyResult<()> {
        self.lock()?.selected_model = value.map(ModelId::new).transpose().map_err(|error| {
            PyValueError::new_err(format!("invalid selected_model for ProxyContext: {error}"))
        })?;
        Ok(())
    }

    #[getter]
    fn selected_target(&self) -> PyResult<Option<String>> {
        Ok(self
            .lock()?
            .selected_target
            .as_ref()
            .map(|target| target.as_str().to_string()))
    }

    #[setter]
    fn set_selected_target(&self, value: Option<String>) -> PyResult<()> {
        self.lock()?.selected_target =
            value.map(LlmTargetId::new).transpose().map_err(|error| {
                PyValueError::new_err(format!("invalid selected_target for ProxyContext: {error}"))
            })?;
        Ok(())
    }

    fn __repr__(&self) -> PyResult<String> {
        let inner = self.lock()?;
        Ok(format!(
            "ProxyContext(request_id={:?}, inbound_format={:?}, selected_model={:?}, selected_target={:?})",
            inner.request_id,
            inner.inbound_format,
            inner.selected_model,
            inner.selected_target,
        ))
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyProxyMetadata>()?;
    module.add_class::<PyProxyContext>()?;
    Ok(())
}
