// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python-facing binding for the Rust-owned Switchyard route table.

use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use switchyard_components::SwitchyardTable;
use switchyard_core::{ChatRequest, ModelId, ProxyContext, Switchyard, SwitchyardError};

use super::context::PyProxyContext;
use super::request::PyChatRequest;
use super::response::PyChatResponse;
use super::switchyard::PySwitchyard;
use crate::component_bindings::stats::PyStatsAccumulator;
use crate::errors::py_core_error;

/// Python-visible control-plane wrapper around `SwitchyardTable`.
#[pyclass(name = "SwitchyardTable")]
pub(crate) struct PySwitchyardTable {
    inner: Arc<RwLock<SwitchyardTable>>,
}

impl Default for PySwitchyardTable {
    fn default() -> Self {
        Self {
            inner: Arc::new(RwLock::new(SwitchyardTable::new())),
        }
    }
}

impl PySwitchyardTable {
    /// Wraps a Rust-built table for Python server and control-plane use.
    pub(crate) fn from_core(inner: SwitchyardTable) -> Self {
        Self {
            inner: Arc::new(RwLock::new(inner)),
        }
    }
}

#[pymethods]
impl PySwitchyardTable {
    /// Creates an empty Rust-owned route table.
    #[new]
    fn py_new() -> Self {
        Self::default()
    }

    /// Inserts a Python-compatible Switchyard chain under a public model ID.
    fn insert(&self, model_id: &str, switchyard: PyRef<'_, PySwitchyard>) -> PyResult<()> {
        let model_id = model_id_from_str(model_id)?;
        self.write_table()?
            .insert(model_id, switchyard.clone_core())
            .map_err(py_core_error)
    }

    /// Returns whether the table has a route for a public model ID.
    fn contains(&self, model_id: &str) -> PyResult<bool> {
        let model_id = model_id_from_str(model_id)?;
        Ok(self.read_table()?.contains(&model_id))
    }

    /// Returns generic `(route_id, display_name)` pairs for host integrations.
    fn model_entries(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let entries = PyList::empty(py);
        for (id, display_name) in self.read_table()?.model_entries() {
            entries.append((id.as_str(), display_name.as_str()))?;
        }
        Ok(entries.unbind().into_any())
    }

    /// Returns the shared stats accumulator when this table was built with stats.
    fn stats_accumulator(&self) -> PyResult<Option<PyStatsAccumulator>> {
        Ok(self
            .read_table()?
            .stats_accumulator()
            .map(PyStatsAccumulator::from_core))
    }

    /// Starts each unique runtime object referenced by the table.
    fn startup<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let table = self.read_table()?.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            table.startup().await.map_err(py_core_error)
        })
    }

    /// Shuts down each unique runtime object referenced by the table.
    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let table = self.read_table()?.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            table.shutdown().await.map_err(py_core_error)
        })
    }

    /// Dispatches a request through the route selected by the request model.
    #[pyo3(signature = (request, *, ctx=None))]
    fn call<'py>(
        &self,
        py: Python<'py>,
        request: Py<PyChatRequest>,
        ctx: Option<Py<PyProxyContext>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py_ctx = match ctx {
            Some(ctx) => ctx,
            None => Py::new(py, PyProxyContext::from_core(py, ProxyContext::default())?)?,
        };
        let mut lease = {
            let ctx_ref = py_ctx.bind(py).borrow();
            ctx_ref.lease()?
        };
        let request = request.bind(py).borrow().clone_core();
        let switchyard = self.route_for_request(&request)?;

        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = switchyard
                .call_with_context(lease.context_mut()?, request)
                .await;
            let restore_result = lease.restore();
            match (result, restore_result) {
                (Ok(response), Ok(())) => Python::attach(|py| {
                    Py::new(py, PyChatResponse::from_core(py, response)?).map(Py::into_any)
                }),
                (Err(error), _) => Err(py_core_error(error)),
                (Ok(_), Err(error)) => Err(error),
            }
        })
    }

    /// Returns the number of registered public model IDs.
    fn __len__(&self) -> PyResult<usize> {
        Ok(self.read_table()?.len())
    }

    /// Returns true when at least one route is registered.
    fn __bool__(&self) -> PyResult<bool> {
        Ok(!self.read_table()?.is_empty())
    }

    /// Implements Python `model_id in table` checks.
    fn __contains__(&self, model_id: &str) -> PyResult<bool> {
        self.contains(model_id)
    }

    /// Returns a concise debug representation for Python users.
    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "SwitchyardTable(routes={})",
            self.read_table()?.len()
        ))
    }
}

impl PySwitchyardTable {
    /// Borrows the route table for read-only Python operations.
    fn read_table(&self) -> PyResult<RwLockReadGuard<'_, SwitchyardTable>> {
        self.inner
            .read()
            .map_err(|_| PyRuntimeError::new_err("SwitchyardTable lock is poisoned"))
    }

    /// Borrows the route table for control-plane mutations.
    fn write_table(&self) -> PyResult<RwLockWriteGuard<'_, SwitchyardTable>> {
        self.inner
            .write()
            .map_err(|_| PyRuntimeError::new_err("SwitchyardTable lock is poisoned"))
    }

    /// Clones the selected route without cloning the entire table on every call.
    fn route_for_request(&self, request: &ChatRequest) -> PyResult<Switchyard> {
        let model_id = request
            .model()
            .ok_or_else(|| {
                py_core_error(SwitchyardError::InvalidConfig(
                    "request model is required to select a configured route".to_string(),
                ))
            })
            .and_then(model_id_from_str)?;
        self.read_table()?
            .get(&model_id)
            .cloned()
            .map_err(py_core_error)
    }
}

/// Converts Python-facing route IDs into validated Rust model IDs.
fn model_id_from_str(value: &str) -> PyResult<ModelId> {
    ModelId::new(value).map_err(|error| py_core_error(SwitchyardError::InvalidId(error)))
}

/// Registers the table binding in the native extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySwitchyardTable>()?;
    Ok(())
}
