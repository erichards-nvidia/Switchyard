// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for concrete request-side components.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Serialize;
use switchyard_components::{
    tracking_enabled_from_env, IntakeRequestProcessor, RandomRoutingRequestProcessor,
    StatsRequestProcessor,
};

use super::config::PyRandomRoutingProcessorConfig;
use crate::core_bindings::context::PyProxyContext;
use crate::core_bindings::request::PyChatRequest;
use crate::errors::py_core_error;
use crate::py_serde::value_to_python;

#[pyclass(name = "StatsRequestProcessor", skip_from_py_object)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PyStatsRequestProcessor {
    inner: StatsRequestProcessor,
}

#[pymethods]
impl PyStatsRequestProcessor {
    #[new]
    fn py_new() -> Self {
        Self {
            inner: StatsRequestProcessor::new(tracking_enabled_from_env()),
        }
    }

    fn startup<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        pyo3_async_runtimes::tokio::future_into_py(py, async { Ok(()) })
    }

    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        pyo3_async_runtimes::tokio::future_into_py(py, async { Ok(()) })
    }

    fn process<'py>(
        &self,
        py: Python<'py>,
        ctx: PyRef<'_, PyProxyContext>,
        request: PyRef<'_, PyChatRequest>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let processor = self.inner;
        let mut lease = ctx.lease()?;
        let request = request.clone_core();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = processor.process(lease.context_mut()?, request).await;
            let restore_result = lease.restore();
            let request = result.map_err(py_core_error)?;
            restore_result?;
            Python::attach(|py| {
                Py::new(py, PyChatRequest::from_core(request)).map(|request| request.into_any())
            })
        })
    }

    fn __repr__(&self) -> &'static str {
        "StatsRequestProcessor()"
    }
}

#[pyclass(name = "IntakeRequestProcessor", skip_from_py_object)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PyIntakeRequestProcessor;

#[pymethods]
impl PyIntakeRequestProcessor {
    #[new]
    fn py_new() -> Self {
        Self
    }

    fn startup<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        pyo3_async_runtimes::tokio::future_into_py(py, async { Ok(()) })
    }

    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        pyo3_async_runtimes::tokio::future_into_py(py, async { Ok(()) })
    }

    fn process<'py>(
        &self,
        py: Python<'py>,
        ctx: PyRef<'_, PyProxyContext>,
        request: PyRef<'_, PyChatRequest>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut lease = ctx.lease()?;
        let request = request.clone_core();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = IntakeRequestProcessor
                .process(lease.context_mut()?, request)
                .await;
            let restore_result = lease.restore();
            let request = result.map_err(py_core_error)?;
            restore_result?;
            Python::attach(|py| {
                Py::new(py, PyChatRequest::from_core(request)).map(|request| request.into_any())
            })
        })
    }

    fn __repr__(&self) -> &'static str {
        "IntakeRequestProcessor()"
    }
}

#[pyclass(name = "RandomRoutingRequestProcessor", skip_from_py_object)]
#[derive(Clone, Debug)]
pub(crate) struct PyRandomRoutingRequestProcessor {
    inner: Arc<RandomRoutingRequestProcessor>,
}

#[pymethods]
impl PyRandomRoutingRequestProcessor {
    #[new]
    fn py_new(config: PyRef<'_, PyRandomRoutingProcessorConfig>) -> PyResult<Self> {
        let processor = Arc::new(
            RandomRoutingRequestProcessor::new(config.clone_core()).map_err(py_core_error)?,
        );
        Ok(Self { inner: processor })
    }

    #[getter]
    fn config(&self) -> PyRandomRoutingProcessorConfig {
        PyRandomRoutingProcessorConfig::from_core(self.inner.config().clone())
    }

    fn startup<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        pyo3_async_runtimes::tokio::future_into_py(py, async { Ok(()) })
    }

    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        pyo3_async_runtimes::tokio::future_into_py(py, async { Ok(()) })
    }

    fn process<'py>(
        &self,
        py: Python<'py>,
        ctx: PyRef<'_, PyProxyContext>,
        request: PyRef<'_, PyChatRequest>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let processor = self.inner.clone();
        let mut lease = ctx.lease()?;
        let request = request.clone_core();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = processor.process(lease.context_mut()?, request).await;
            let restore_result = lease.restore();
            let request = result.map_err(py_core_error)?;
            restore_result?;
            Python::attach(|py| {
                Py::new(py, PyChatRequest::from_core(request)).map(|request| request.into_any())
            })
        })
    }

    #[pyo3(signature = (original_model=None))]
    fn select(&self, py: Python<'_>, original_model: Option<String>) -> PyResult<Py<PyAny>> {
        let decision = self.inner.select(original_model).map_err(py_core_error)?;
        to_python(py, &decision)
    }

    fn __repr__(&self) -> &'static str {
        "RandomRoutingRequestProcessor()"
    }
}

fn to_python(py: Python<'_>, value: &impl Serialize) -> PyResult<Py<PyAny>> {
    let value =
        serde_json::to_value(value).map_err(|error| PyValueError::new_err(error.to_string()))?;
    value_to_python(py, &value)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStatsRequestProcessor>()?;
    module.add_class::<PyIntakeRequestProcessor>()?;
    module.add_class::<PyRandomRoutingRequestProcessor>()?;
    Ok(())
}
