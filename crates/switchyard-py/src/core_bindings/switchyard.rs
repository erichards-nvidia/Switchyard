// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python-facing Rust-owned Switchyard chain binding.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use switchyard_core::{ChatRequest, ChatResponse, LlmTargetId, ProxyContext, Switchyard};

use super::context::PyProxyContext;
use super::executor::backend_from_python;
use super::pipeline::{PyRequestPipeline, PyResponsePipeline};
use super::request::{request_type_name, PyChatRequest};
use super::response::PyChatResponse;
use crate::errors::py_core_error;

#[pyclass(name = "Switchyard")]
pub(crate) struct PySwitchyard {
    inner: Switchyard,
    request_pipeline: Py<PyRequestPipeline>,
    backend: Py<PyAny>,
    response_pipeline: Py<PyResponsePipeline>,
    translator: Py<PyAny>,
}

impl PySwitchyard {
    /// Clones the Rust-owned executable chain for host-owned table insertion.
    pub(crate) fn clone_core(&self) -> Switchyard {
        self.inner.clone()
    }
}

#[pymethods]
impl PySwitchyard {
    #[classattr]
    fn state_key() -> &'static str {
        "switchyard"
    }

    #[new]
    #[pyo3(signature = (*, request_processors=None, backend, response_processors=None, translator, fallback_target_on_evict=None))]
    fn py_new(
        py: Python<'_>,
        request_processors: Option<&Bound<'_, PyAny>>,
        backend: &Bound<'_, PyAny>,
        response_processors: Option<&Bound<'_, PyAny>>,
        translator: &Bound<'_, PyAny>,
        fallback_target_on_evict: Option<String>,
    ) -> PyResult<Self> {
        let request_pipeline = Py::new(
            py,
            PyRequestPipeline::from_processors(py, request_processors)?,
        )?;
        let response_pipeline = Py::new(
            py,
            PyResponsePipeline::from_processors(py, response_processors)?,
        )?;

        let request_processor = request_pipeline.bind(py).borrow().native_processor();
        let backend_arc = backend_from_python(backend)?;
        let response_processor = response_pipeline.bind(py).borrow().native_processor();

        let mut builder = Switchyard::builder()
            .request_processor(request_processor)
            .backend(backend_arc)
            .response_processor(response_processor);
        if let Some(target_id) = fallback_target_on_evict {
            let target = LlmTargetId::new(target_id).map_err(|error| {
                PyValueError::new_err(format!("invalid fallback_target_on_evict: {error}"))
            })?;
            builder = builder.fallback_target_on_evict(target);
        }
        let inner = builder.build();

        Ok(Self {
            inner,
            request_pipeline,
            backend: backend.clone().unbind(),
            response_pipeline,
            translator: translator.clone().unbind(),
        })
    }

    #[getter(_request_pipeline)]
    fn request_pipeline(&self, py: Python<'_>) -> Py<PyRequestPipeline> {
        self.request_pipeline.clone_ref(py)
    }

    #[getter(_backend)]
    fn backend(&self, py: Python<'_>) -> Py<PyAny> {
        self.backend.clone_ref(py)
    }

    #[getter(_response_pipeline)]
    fn response_pipeline(&self, py: Python<'_>) -> Py<PyResponsePipeline> {
        self.response_pipeline.clone_ref(py)
    }

    #[getter(_translator)]
    fn translator(&self, py: Python<'_>) -> Py<PyAny> {
        self.translator.clone_ref(py)
    }

    fn iter_components(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let mut components = self
            .request_pipeline
            .bind(py)
            .borrow()
            .flattened_components(py)?;
        components.push(self.backend.clone_ref(py));
        components.extend(
            self.response_pipeline
                .bind(py)
                .borrow()
                .flattened_components(py)?,
        );
        components.push(self.translator.clone_ref(py));
        Ok(components)
    }

    #[pyo3(signature = (request, *, ctx=None))]
    fn call<'py>(
        &self,
        py: Python<'py>,
        request: Py<PyChatRequest>,
        ctx: Option<Py<PyProxyContext>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let executor = self.inner.clone();
        let translator = self.translator.clone_ref(py);
        let py_ctx = match ctx {
            Some(ctx) => ctx,
            None => Py::new(py, PyProxyContext::from_core(py, ProxyContext::default())?)?,
        };
        let mut lease = {
            let ctx_ref = py_ctx.bind(py).borrow();
            ctx_ref.lease()?
        };
        let request = request.bind(py).borrow().clone_core();
        let request_type = request_type_name(request.request_type());
        let backend_name = backend_type_name(py, &self.backend);

        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = executor
                .call_with_context_parts(lease.context_mut()?, request)
                .await;
            let restore_result = lease.restore();
            match (result, restore_result) {
                (Ok((request, response)), Ok(())) => {
                    let translated = translate(translator, py_ctx, request, response).await;
                    if let Err(error) = &translated {
                        log_chain_error(error, &backend_name, request_type);
                    }
                    translated
                }
                (Err(error), _) => {
                    log_chain_error(&error, &backend_name, request_type);
                    Err(py_core_error(error))
                }
                (Ok(_), Err(error)) => {
                    log_chain_error(&error, &backend_name, request_type);
                    Err(error)
                }
            }
        })
    }

    fn __repr__(&self) -> &'static str {
        "Switchyard()"
    }
}

fn log_chain_error(error: &dyn std::fmt::Display, backend_name: &str, request_type: &'static str) {
    tracing::error!(
        error = %error,
        backend = backend_name,
        request_type = request_type,
        "chain error"
    );
}

fn backend_type_name(py: Python<'_>, backend: &Py<PyAny>) -> String {
    backend
        .bind(py)
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "<unknown>".to_string())
}

async fn translate(
    translator: Py<PyAny>,
    ctx: Py<PyProxyContext>,
    request: ChatRequest,
    response: ChatResponse,
) -> PyResult<Py<PyAny>> {
    let future = Python::attach(|py| {
        let py_request = Py::new(py, PyChatRequest::from_core(request))?;
        let py_response = Py::new(py, PyChatResponse::from_core(py, response)?)?;
        let awaitable = translator
            .bind(py)
            .call_method1("translate", (ctx.clone_ref(py), py_request, py_response))?;
        pyo3_async_runtimes::tokio::into_future(awaitable)
    })?;
    future.await
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySwitchyard>()?;
    Ok(())
}
