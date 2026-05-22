// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for Rust-owned request and response pipelines.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyIterator, PyTuple};
use switchyard_core::{
    ChatRequest, ChatResponse, ProxyContext, RequestProcessor, ResponseProcessor, Result,
    SwitchyardError,
};

use super::context::PyProxyContext;
use super::executor::{request_processor_from_python, response_processor_from_python};
use super::request::PyChatRequest;
use super::response::PyChatResponse;
use super::roles::{PyRequestProcessor, PyResponseProcessor};
use crate::errors::py_core_error;

/// Mutable Rust view behind Python's `RequestPipeline`.
///
/// The shared `Arc<Mutex<...>>` is required because Python keeps exposing
/// `pipeline.then(...)` and `Switchyard._request_pipeline` after construction;
/// the already-built Rust executor must observe those later appends. Runtime
/// reads clone the `Arc` list before awaiting, so no lock is held across an
/// async processor call.
#[derive(Clone, Default)]
struct MutableRequestPipeline {
    processors: Arc<Mutex<Vec<Arc<dyn RequestProcessor>>>>,
}

impl MutableRequestPipeline {
    fn new(processors: Vec<Arc<dyn RequestProcessor>>) -> Self {
        Self {
            processors: Arc::new(Mutex::new(processors)),
        }
    }

    fn processors(&self) -> Result<Vec<Arc<dyn RequestProcessor>>> {
        self.processors
            .lock()
            .map(|processors| processors.clone())
            .map_err(|_| SwitchyardError::Processor("RequestPipeline lock is poisoned".into()))
    }

    fn push(&self, processor: Arc<dyn RequestProcessor>) -> Result<()> {
        self.processors
            .lock()
            .map_err(|_| SwitchyardError::Processor("RequestPipeline lock is poisoned".into()))?
            .push(processor);
        Ok(())
    }

    fn len(&self) -> Result<usize> {
        self.processors
            .lock()
            .map(|processors| processors.len())
            .map_err(|_| SwitchyardError::Processor("RequestPipeline lock is poisoned".into()))
    }

    async fn process_core(
        &self,
        ctx: &mut ProxyContext,
        mut request: ChatRequest,
    ) -> Result<ChatRequest> {
        for processor in self.processors()? {
            request = processor.process(ctx, request).await?;
        }
        Ok(request)
    }
}

#[async_trait]
impl RequestProcessor for MutableRequestPipeline {
    async fn process(&self, ctx: &mut ProxyContext, request: ChatRequest) -> Result<ChatRequest> {
        self.process_core(ctx, request).await
    }

    async fn startup(&self) -> Result<()> {
        let processors = self.processors()?;
        let mut started: Vec<Arc<dyn RequestProcessor>> = Vec::new();
        for processor in processors {
            if let Err(error) = processor.startup().await {
                for started_processor in started.into_iter().rev() {
                    let _ = started_processor.shutdown().await;
                }
                return Err(error);
            }
            started.push(processor);
        }
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        let mut first_error = None;
        for processor in self.processors()?.into_iter().rev() {
            if let Err(error) = processor.shutdown().await {
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

/// Mutable Rust view behind Python's `ResponsePipeline`.
///
/// The shared `Arc<Mutex<...>>` is required because Python keeps exposing
/// `pipeline.then(...)` and `Switchyard._response_pipeline` after construction;
/// the already-built Rust executor must observe those later appends. Runtime
/// reads clone the `Arc` list before awaiting, so no lock is held across an
/// async processor call.
#[derive(Clone, Default)]
struct MutableResponsePipeline {
    processors: Arc<Mutex<Vec<Arc<dyn ResponseProcessor>>>>,
}

impl MutableResponsePipeline {
    fn new(processors: Vec<Arc<dyn ResponseProcessor>>) -> Self {
        Self {
            processors: Arc::new(Mutex::new(processors)),
        }
    }

    fn processors(&self) -> Result<Vec<Arc<dyn ResponseProcessor>>> {
        self.processors
            .lock()
            .map(|processors| processors.clone())
            .map_err(|_| SwitchyardError::Processor("ResponsePipeline lock is poisoned".into()))
    }

    fn push(&self, processor: Arc<dyn ResponseProcessor>) -> Result<()> {
        self.processors
            .lock()
            .map_err(|_| SwitchyardError::Processor("ResponsePipeline lock is poisoned".into()))?
            .push(processor);
        Ok(())
    }

    fn len(&self) -> Result<usize> {
        self.processors
            .lock()
            .map(|processors| processors.len())
            .map_err(|_| SwitchyardError::Processor("ResponsePipeline lock is poisoned".into()))
    }

    async fn process_core(
        &self,
        ctx: &mut ProxyContext,
        mut response: ChatResponse,
    ) -> Result<ChatResponse> {
        for processor in self.processors()? {
            response = processor.process(ctx, response).await?;
        }
        Ok(response)
    }
}

#[async_trait]
impl ResponseProcessor for MutableResponsePipeline {
    async fn process(
        &self,
        ctx: &mut ProxyContext,
        response: ChatResponse,
    ) -> Result<ChatResponse> {
        self.process_core(ctx, response).await
    }

    async fn startup(&self) -> Result<()> {
        let processors = self.processors()?;
        let mut started: Vec<Arc<dyn ResponseProcessor>> = Vec::new();
        for processor in processors {
            if let Err(error) = processor.startup().await {
                for started_processor in started.into_iter().rev() {
                    let _ = started_processor.shutdown().await;
                }
                return Err(error);
            }
            started.push(processor);
        }
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        let mut first_error = None;
        for processor in self.processors()?.into_iter().rev() {
            if let Err(error) = processor.shutdown().await {
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

#[pyclass(name = "RequestPipeline", extends = PyRequestProcessor)]
pub(crate) struct PyRequestPipeline {
    inner: MutableRequestPipeline,
    components: Arc<Mutex<Vec<Py<PyAny>>>>,
}

impl PyRequestPipeline {
    pub(crate) fn from_processors(
        py: Python<'_>,
        processors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyRequestProcessor)> {
        let (processors, components) = match processors {
            Some(processors) if !processors.is_none() => {
                let components = components_from_iterable(processors)?;
                (
                    request_processors_from_request_components(py, &components)?,
                    components,
                )
            }
            _ => (Vec::new(), Vec::new()),
        };
        let inner = MutableRequestPipeline::new(processors);
        let native: Arc<dyn RequestProcessor> = Arc::new(inner.clone());
        Ok((
            Self {
                inner,
                components: Arc::new(Mutex::new(components)),
            },
            PyRequestProcessor::from_native(native),
        ))
    }

    pub(crate) fn native_processor(&self) -> Arc<dyn RequestProcessor> {
        Arc::new(self.inner.clone())
    }

    pub(crate) fn flattened_components(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        flatten_request_components(py, self.components(py)?)
    }

    fn components(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.components
            .lock()
            .map(|components| {
                components
                    .iter()
                    .map(|component| component.clone_ref(py))
                    .collect()
            })
            .map_err(|_| PyValueError::new_err("RequestPipeline lock is poisoned"))
    }
}

#[pymethods]
impl PyRequestPipeline {
    #[new]
    #[pyo3(signature = (processors=None))]
    fn py_new(
        py: Python<'_>,
        processors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyRequestProcessor)> {
        Self::from_processors(py, processors)
    }

    #[getter]
    fn processors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.components(py)?)
    }

    #[getter(_processors)]
    fn private_processors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.processors(py)
    }

    fn __len__(&self) -> PyResult<usize> {
        self.inner.len().map_err(py_core_error)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.processors(py)?.call_method0("__iter__")
    }

    fn iter_processors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        PyTuple::new(py, self.flattened_components(py)?)?.call_method0("__iter__")
    }

    fn then<'py>(
        slf: PyRefMut<'py, Self>,
        processor: &Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let index = slf.inner.len().map_err(py_core_error)?;
        let processor_arc = request_processor_from_python(processor, index, "RequestPipeline")?;
        slf.inner.push(processor_arc).map_err(py_core_error)?;
        slf.components
            .lock()
            .map_err(|_| PyValueError::new_err("RequestPipeline lock is poisoned"))?
            .push(processor.clone().unbind());
        Ok(slf)
    }

    fn process<'py>(
        &self,
        py: Python<'py>,
        ctx: PyRef<'_, PyProxyContext>,
        request: Py<PyChatRequest>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.inner.len().map_err(py_core_error)? == 0 {
            return pyo3_async_runtimes::tokio::future_into_py(py, async move {
                Ok(request.into_any())
            });
        }
        let pipeline = self.inner.clone();
        let mut lease = ctx.lease()?;
        let request_core = request.bind(py).borrow().clone_core();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = pipeline
                .process_core(lease.context_mut()?, request_core)
                .await;
            let restore_result = lease.restore();
            let request = result.map_err(py_core_error)?;
            restore_result?;
            Python::attach(|py| {
                Py::new(py, PyChatRequest::from_core(request)).map(|request| request.into_any())
            })
        })
    }

    fn startup<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pipeline = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            pipeline.startup().await.map_err(py_core_error)
        })
    }

    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pipeline = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            pipeline.shutdown().await.map_err(py_core_error)
        })
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!("RequestPipeline(processors={})", self.__len__()?))
    }
}

#[pyclass(name = "ResponsePipeline", extends = PyResponseProcessor)]
pub(crate) struct PyResponsePipeline {
    inner: MutableResponsePipeline,
    components: Arc<Mutex<Vec<Py<PyAny>>>>,
}

impl PyResponsePipeline {
    pub(crate) fn from_processors(
        py: Python<'_>,
        processors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyResponseProcessor)> {
        let (processors, components) = match processors {
            Some(processors) if !processors.is_none() => {
                let components = components_from_iterable(processors)?;
                (
                    response_processors_from_response_components(py, &components)?,
                    components,
                )
            }
            _ => (Vec::new(), Vec::new()),
        };
        let inner = MutableResponsePipeline::new(processors);
        let native: Arc<dyn ResponseProcessor> = Arc::new(inner.clone());
        Ok((
            Self {
                inner,
                components: Arc::new(Mutex::new(components)),
            },
            PyResponseProcessor::from_native(native),
        ))
    }

    pub(crate) fn native_processor(&self) -> Arc<dyn ResponseProcessor> {
        Arc::new(self.inner.clone())
    }

    pub(crate) fn flattened_components(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        flatten_response_components(py, self.components(py)?)
    }

    fn components(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.components
            .lock()
            .map(|components| {
                components
                    .iter()
                    .map(|component| component.clone_ref(py))
                    .collect()
            })
            .map_err(|_| PyValueError::new_err("ResponsePipeline lock is poisoned"))
    }
}

#[pymethods]
impl PyResponsePipeline {
    #[new]
    #[pyo3(signature = (processors=None))]
    fn py_new(
        py: Python<'_>,
        processors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyResponseProcessor)> {
        Self::from_processors(py, processors)
    }

    #[getter]
    fn processors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.components(py)?)
    }

    #[getter(_processors)]
    fn private_processors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.processors(py)
    }

    fn __len__(&self) -> PyResult<usize> {
        self.inner.len().map_err(py_core_error)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.processors(py)?.call_method0("__iter__")
    }

    fn iter_processors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        PyTuple::new(py, self.flattened_components(py)?)?.call_method0("__iter__")
    }

    fn then<'py>(
        slf: PyRefMut<'py, Self>,
        processor: &Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let index = slf.inner.len().map_err(py_core_error)?;
        let processor_arc = response_processor_from_python(processor, index, "ResponsePipeline")?;
        slf.inner.push(processor_arc).map_err(py_core_error)?;
        slf.components
            .lock()
            .map_err(|_| PyValueError::new_err("ResponsePipeline lock is poisoned"))?
            .push(processor.clone().unbind());
        Ok(slf)
    }

    fn process<'py>(
        &self,
        py: Python<'py>,
        ctx: PyRef<'_, PyProxyContext>,
        response: Py<PyChatResponse>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.inner.len().map_err(py_core_error)? == 0 {
            return pyo3_async_runtimes::tokio::future_into_py(py, async move {
                Ok(response.into_any())
            });
        }
        let pipeline = self.inner.clone();
        let mut lease = ctx.lease()?;
        let response_core = response.bind(py).borrow_mut().take_core(py)?;
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = pipeline
                .process_core(lease.context_mut()?, response_core)
                .await;
            let restore_result = lease.restore();
            let response = result.map_err(py_core_error)?;
            restore_result?;
            Python::attach(|py| {
                Py::new(py, PyChatResponse::from_core(py, response)?)
                    .map(|response| response.into_any())
            })
        })
    }

    fn startup<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pipeline = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            pipeline.startup().await.map_err(py_core_error)
        })
    }

    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pipeline = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            pipeline.shutdown().await.map_err(py_core_error)
        })
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!("ResponsePipeline(processors={})", self.__len__()?))
    }
}

fn components_from_iterable(value: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
    let iterator = PyIterator::from_object(value)?;
    iterator
        .map(|item| item.map(|item| item.clone().unbind()))
        .collect()
}

fn request_processors_from_request_components(
    py: Python<'_>,
    components: &[Py<PyAny>],
) -> PyResult<Vec<Arc<dyn RequestProcessor>>> {
    components
        .iter()
        .enumerate()
        .map(|(index, component)| {
            request_processor_from_python(component.bind(py), index, "RequestPipeline")
        })
        .collect()
}

fn response_processors_from_response_components(
    py: Python<'_>,
    components: &[Py<PyAny>],
) -> PyResult<Vec<Arc<dyn ResponseProcessor>>> {
    components
        .iter()
        .enumerate()
        .map(|(index, component)| {
            response_processor_from_python(component.bind(py), index, "ResponsePipeline")
        })
        .collect()
}

fn flatten_request_components(
    py: Python<'_>,
    components: Vec<Py<PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let mut flattened = Vec::new();
    for component in components {
        let bound = component.bind(py);
        if let Ok(pipeline) = bound.extract::<PyRef<'_, PyRequestPipeline>>() {
            flattened.extend(pipeline.flattened_components(py)?);
        } else {
            flattened.push(component.clone_ref(py));
        }
    }
    Ok(flattened)
}

fn flatten_response_components(
    py: Python<'_>,
    components: Vec<Py<PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let mut flattened = Vec::new();
    for component in components {
        let bound = component.bind(py);
        if let Ok(pipeline) = bound.extract::<PyRef<'_, PyResponsePipeline>>() {
            flattened.extend(pipeline.flattened_components(py)?);
        } else {
            flattened.push(component.clone_ref(py));
        }
    }
    Ok(flattened)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRequestPipeline>()?;
    module.add_class::<PyResponsePipeline>()?;
    Ok(())
}
