// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python adapters used by Rust-owned Switchyard bindings.

use std::sync::Arc;

use async_trait::async_trait;
use pyo3::exceptions::{PyNotImplementedError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyIterator;
use switchyard_core::{
    ChatRequest, ChatRequestType, ChatResponse, LlmBackend, ProxyContext, RequestProcessor,
    ResponseProcessor, Result, SwitchyardError,
};

use super::context::PyProxyContext;
use super::request::{request_type_from_python, PyChatRequest};
use super::response::PyChatResponse;
use super::roles::{PyLlmBackend, PyRequestProcessor, PyResponseProcessor};

struct PythonRequestProcessorAdapter {
    component: Py<PyAny>,
}

impl PythonRequestProcessorAdapter {
    fn new(component: Py<PyAny>) -> Self {
        Self { component }
    }
}

#[async_trait]
impl RequestProcessor for PythonRequestProcessorAdapter {
    async fn process(&self, ctx: &mut ProxyContext, request: ChatRequest) -> Result<ChatRequest> {
        let py_ctx = python_context_from_core(ctx, "request processor")?;
        let future = Python::attach(|py| {
            let py_request = Py::new(py, PyChatRequest::from_core(request))?;
            let awaitable = self
                .component
                .bind(py)
                .call_method1("process", (py_ctx.clone_ref(py), py_request))?;
            pyo3_async_runtimes::tokio::into_future(awaitable)
        });
        let result = match future {
            Ok(future) => future.await,
            Err(error) => {
                restore_context(&py_ctx, ctx, "request processor")?;
                return Err(processor_error(error));
            }
        };
        let request = match result {
            Ok(value) => Python::attach(|py| chat_request_from_python(py, value)),
            Err(error) => Err(error),
        };
        let restore_result = restore_context(&py_ctx, ctx, "request processor");
        let request = request.map_err(processor_error)?;
        restore_result?;
        Ok(request)
    }

    async fn startup(&self) -> Result<()> {
        call_python_lifecycle(clone_py(&self.component), "startup", "request processor").await
    }

    async fn shutdown(&self) -> Result<()> {
        call_python_lifecycle(clone_py(&self.component), "shutdown", "request processor").await
    }
}

struct PythonLlmBackendAdapter {
    component: Py<PyAny>,
    supported_request_types: Vec<ChatRequestType>,
}

impl PythonLlmBackendAdapter {
    fn new(component: Py<PyAny>, supported_request_types: Vec<ChatRequestType>) -> Self {
        Self {
            component,
            supported_request_types,
        }
    }
}

#[async_trait]
impl LlmBackend for PythonLlmBackendAdapter {
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &self.supported_request_types
    }

    async fn call(&self, ctx: &mut ProxyContext, request: &ChatRequest) -> Result<ChatResponse> {
        let py_ctx = python_context_from_core(ctx, "backend")?;
        // PyChatRequest is an owned, mutable Python object and may live across
        // an awaited Python backend call. Cloning here preserves the Rust
        // LlmBackend `&ChatRequest` immutability contract without holding a
        // borrowed Rust request across the Python async boundary.
        let request = request.clone();
        let future = Python::attach(|py| {
            let py_request = Py::new(py, PyChatRequest::from_core(request))?;
            let awaitable = self
                .component
                .bind(py)
                .call_method1("call", (py_ctx.clone_ref(py), py_request))?;
            pyo3_async_runtimes::tokio::into_future(awaitable)
        });
        let result = match future {
            Ok(future) => future.await,
            Err(error) => {
                let selected = ctx.selected_target().map(|id| id.as_str().to_string());
                restore_context(&py_ctx, ctx, "backend")?;
                return Err(backend_error_with_ctx(error, selected));
            }
        };
        let response = match result {
            Ok(value) => Python::attach(|py| chat_response_from_python(py, value)),
            Err(error) => Err(error),
        };
        let restore_result = restore_context(&py_ctx, ctx, "backend");
        let selected = ctx.selected_target().map(|id| id.as_str().to_string());
        let response = response.map_err(|err| backend_error_with_ctx(err, selected))?;
        restore_result?;
        Ok(response)
    }

    async fn startup(&self) -> Result<()> {
        call_python_lifecycle(clone_py(&self.component), "startup", "backend").await
    }

    async fn shutdown(&self) -> Result<()> {
        call_python_lifecycle(clone_py(&self.component), "shutdown", "backend").await
    }
}

struct PythonResponseProcessorAdapter {
    component: Py<PyAny>,
}

impl PythonResponseProcessorAdapter {
    fn new(component: Py<PyAny>) -> Self {
        Self { component }
    }
}

#[async_trait]
impl ResponseProcessor for PythonResponseProcessorAdapter {
    async fn process(
        &self,
        ctx: &mut ProxyContext,
        response: ChatResponse,
    ) -> Result<ChatResponse> {
        let py_ctx = python_context_from_core(ctx, "response processor")?;
        let future = Python::attach(|py| {
            let py_response = Py::new(py, PyChatResponse::from_core(py, response)?)?;
            let awaitable = self
                .component
                .bind(py)
                .call_method1("process", (py_ctx.clone_ref(py), py_response))?;
            pyo3_async_runtimes::tokio::into_future(awaitable)
        });
        let result = match future {
            Ok(future) => future.await,
            Err(error) => {
                restore_context(&py_ctx, ctx, "response processor")?;
                return Err(processor_error(error));
            }
        };
        let response = match result {
            Ok(value) => Python::attach(|py| chat_response_from_python(py, value)),
            Err(error) => Err(error),
        };
        let restore_result = restore_context(&py_ctx, ctx, "response processor");
        let response = response.map_err(processor_error)?;
        restore_result?;
        Ok(response)
    }

    async fn startup(&self) -> Result<()> {
        call_python_lifecycle(clone_py(&self.component), "startup", "response processor").await
    }

    async fn shutdown(&self) -> Result<()> {
        call_python_lifecycle(clone_py(&self.component), "shutdown", "response processor").await
    }
}

pub(crate) fn request_processor_from_python(
    item: &Bound<'_, PyAny>,
    index: usize,
    owner: &'static str,
) -> PyResult<Arc<dyn RequestProcessor>> {
    let processor = item
        .extract::<PyRef<'_, PyRequestProcessor>>()
        .map_err(|_| wrong_role_error(owner, "processor", index, "RequestProcessor", item))?;
    Ok(match processor.native() {
        Some(native) => native,
        None => Arc::new(PythonRequestProcessorAdapter::new(item.clone().unbind())),
    })
}

pub(crate) fn response_processor_from_python(
    item: &Bound<'_, PyAny>,
    index: usize,
    owner: &'static str,
) -> PyResult<Arc<dyn ResponseProcessor>> {
    let processor = item
        .extract::<PyRef<'_, PyResponseProcessor>>()
        .map_err(|_| wrong_role_error(owner, "processor", index, "ResponseProcessor", item))?;
    Ok(match processor.native() {
        Some(native) => native,
        None => Arc::new(PythonResponseProcessorAdapter::new(item.clone().unbind())),
    })
}

pub(crate) fn backend_from_python(backend: &Bound<'_, PyAny>) -> PyResult<Arc<dyn LlmBackend>> {
    let backend_ref = backend.extract::<PyRef<'_, PyLlmBackend>>()?;
    if let Some(native) = backend_ref.native() {
        return Ok(native);
    }
    let component = backend.clone().unbind();
    let supported_request_types =
        Python::attach(|py| python_backend_supported_request_types(py, component.bind(py)))?;
    Ok(Arc::new(PythonLlmBackendAdapter::new(
        component,
        supported_request_types,
    )))
}

fn wrong_role_error(
    owner: &'static str,
    slot: &'static str,
    index: usize,
    expected: &'static str,
    value: &Bound<'_, PyAny>,
) -> PyErr {
    let actual = value
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "<unknown>".to_string());
    PyTypeError::new_err(format!(
        "{owner} {slot} at index {index} must be {expected}, got {actual}"
    ))
}

fn python_backend_supported_request_types(
    py: Python<'_>,
    backend: &Bound<'_, PyAny>,
) -> PyResult<Vec<ChatRequestType>> {
    let result = (|| {
        let supported = backend.getattr("supported_request_types")?;
        let supported = if supported.is_callable() {
            supported.call0()?
        } else {
            supported
        };
        request_types_from_python(&supported)
    })();
    match result {
        Ok(request_types) => Ok(request_types),
        Err(error) if error.is_instance_of::<PyNotImplementedError>(py) => {
            Ok(default_python_backend_request_types())
        }
        Err(error) => Err(error),
    }
}

fn default_python_backend_request_types() -> Vec<ChatRequestType> {
    vec![
        ChatRequestType::OpenAiChat,
        ChatRequestType::OpenAiResponses,
        ChatRequestType::Anthropic,
    ]
}

fn request_types_from_python(value: &Bound<'_, PyAny>) -> PyResult<Vec<ChatRequestType>> {
    let iterator = PyIterator::from_object(value)?;
    let mut request_types = Vec::new();
    for item in iterator {
        request_types.push(request_type_from_python(&item?)?);
    }
    if request_types.is_empty() {
        return Err(PyTypeError::new_err(
            "LLMBackend.supported_request_types must be non-empty",
        ));
    }
    Ok(request_types)
}

fn chat_request_from_python(py: Python<'_>, value: Py<PyAny>) -> PyResult<ChatRequest> {
    let request = value
        .bind(py)
        .extract::<PyRef<'_, PyChatRequest>>()
        .map_err(|error| PyTypeError::new_err(error.to_string()))?;
    Ok(request.clone_core())
}

fn chat_response_from_python(py: Python<'_>, value: Py<PyAny>) -> PyResult<ChatResponse> {
    let mut response = value
        .bind(py)
        .extract::<PyRefMut<'_, PyChatResponse>>()
        .map_err(|error| PyTypeError::new_err(error.to_string()))?;
    response.take_core(py)
}

fn python_context_from_core(
    ctx: &mut ProxyContext,
    role_name: &'static str,
) -> Result<Py<PyProxyContext>> {
    Python::attach(|py| {
        let core = std::mem::take(ctx);
        Py::new(py, PyProxyContext::from_core(py, core)?)
    })
    .map_err(|error| component_error(role_name, error))
}

fn restore_context(
    py_ctx: &Py<PyProxyContext>,
    ctx: &mut ProxyContext,
    role_name: &'static str,
) -> Result<()> {
    let restored = Python::attach(|py| py_ctx.bind(py).borrow().take_core())
        .map_err(|error| component_error(role_name, error))?;
    *ctx = restored;
    Ok(())
}

fn clone_py(value: &Py<PyAny>) -> Py<PyAny> {
    Python::attach(|py| value.clone_ref(py))
}

async fn call_python_lifecycle(
    component: Py<PyAny>,
    method: &'static str,
    role_name: &'static str,
) -> Result<()> {
    let future = Python::attach(|py| {
        let awaitable = component.bind(py).call_method0(method)?;
        pyo3_async_runtimes::tokio::into_future(awaitable)
    })
    .map_err(|error| component_error(role_name, error))?;
    future
        .await
        .map(|_| ())
        .map_err(|error| component_error(role_name, error))
}

fn component_error(role_name: &'static str, error: PyErr) -> SwitchyardError {
    match role_name {
        "backend" => backend_error(error),
        _ => processor_error(error),
    }
}

fn processor_error(error: PyErr) -> SwitchyardError {
    SwitchyardError::Processor(error.to_string())
}

fn backend_error(error: PyErr) -> SwitchyardError {
    backend_error_with_ctx(error, None)
}

/// Convert a Python backend exception into a typed Switchyard error.
///
/// Preserves the `ContextWindowExceeded` variant across the Python boundary so
/// the Rust chain executor's evict-and-reroute logic still fires when an inner
/// native backend's overflow propagates through a Python `LLMBackend` wrapper
/// (e.g. `DeterministicRoutingLLMBackend` dispatching to a Rust
/// `StatsLlmBackend`).
///
/// `target_id` / `model` are read from the Python exception's attributes
/// (attached by `py_core_error` when the inner Rust error was already typed),
/// falling back to `selected_target` when a user-raised exception didn't set
/// them. The bridge only stamps `"unknown"` for `model` as a last resort.
fn backend_error_with_ctx(error: PyErr, selected_target: Option<String>) -> SwitchyardError {
    Python::attach(|py| {
        let is_context_overflow =
            error.is_instance_of::<crate::errors::SwitchyardContextWindowExceededError>(py);
        if !is_context_overflow {
            return SwitchyardError::Backend(error.to_string());
        }
        let bound = error.value(py);
        let target_id = bound
            .getattr("target_id")
            .ok()
            .and_then(|attr| attr.extract::<String>().ok())
            .or(selected_target)
            .unwrap_or_else(|| "unknown".to_string());
        let model = bound
            .getattr("model")
            .ok()
            .and_then(|attr| attr.extract::<String>().ok())
            .unwrap_or_else(|| "unknown".to_string());
        SwitchyardError::ContextWindowExceeded {
            target_id,
            model,
            message: error.to_string(),
        }
    })
}
