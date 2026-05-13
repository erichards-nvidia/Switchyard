// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for Rust-owned chat response values.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::{stream, Stream, StreamExt};
use pyo3::exceptions::{PyAttributeError, PyRuntimeError, PyStopAsyncIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyType;
use serde_json::Value;
use switchyard_core::{BoxResponseStream, ChatResponse, ChatResponseType, StreamEvent};

use crate::errors::py_core_error;
use crate::py_serde::{value_from_python, value_to_python};

#[pyclass(name = "ChatResponseType", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PyChatResponseType {
    inner: ChatResponseType,
}

impl PyChatResponseType {
    const fn new(inner: ChatResponseType) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyChatResponseType {
    #[classattr]
    const OPENAI_COMPLETION: Self = Self::new(ChatResponseType::OpenAiCompletion);

    #[classattr]
    const OPENAI_STREAM: Self = Self::new(ChatResponseType::OpenAiStream);

    #[classattr]
    const OPENAI_RESPONSES_COMPLETION: Self =
        Self::new(ChatResponseType::OpenAiResponsesCompletion);

    #[classattr]
    const OPENAI_RESPONSES_STREAM: Self = Self::new(ChatResponseType::OpenAiResponsesStream);

    #[classattr]
    const ANTHROPIC_COMPLETION: Self = Self::new(ChatResponseType::AnthropicCompletion);

    #[classattr]
    const ANTHROPIC_STREAM: Self = Self::new(ChatResponseType::AnthropicStream);

    #[getter]
    fn value(&self) -> &'static str {
        response_type_name(self.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "ChatResponseType.{}",
            response_type_variant_name(self.inner)
        )
    }

    fn __str__(&self) -> &'static str {
        response_type_name(self.inner)
    }

    fn __hash__(&self) -> isize {
        match self.inner {
            ChatResponseType::OpenAiCompletion => 1,
            ChatResponseType::OpenAiStream => 2,
            ChatResponseType::OpenAiResponsesCompletion => 3,
            ChatResponseType::OpenAiResponsesStream => 4,
            ChatResponseType::AnthropicCompletion => 5,
            ChatResponseType::AnthropicStream => 6,
        }
    }
}

enum PyChatResponseInner {
    Buffered {
        response_type: ChatResponseType,
        body: Value,
    },
    Stream {
        response_type: ChatResponseType,
        stream: Py<PyResponseStream>,
    },
}

#[pyclass(name = "ChatResponse")]
pub(crate) struct PyChatResponse {
    inner: PyChatResponseInner,
}

#[pymethods]
impl PyChatResponse {
    #[classmethod]
    fn openai_completion(_cls: &Bound<'_, PyType>, body: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: PyChatResponseInner::Buffered {
                response_type: ChatResponseType::OpenAiCompletion,
                body: value_from_python(body)?,
            },
        })
    }

    #[classmethod]
    fn openai_stream(_cls: &Bound<'_, PyType>, stream: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::stream_response(stream.py(), ChatResponseType::OpenAiStream, stream)
    }

    #[classmethod]
    fn openai_responses_completion(
        _cls: &Bound<'_, PyType>,
        body: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: PyChatResponseInner::Buffered {
                response_type: ChatResponseType::OpenAiResponsesCompletion,
                body: value_from_python(body)?,
            },
        })
    }

    #[classmethod]
    fn openai_responses_stream(
        _cls: &Bound<'_, PyType>,
        stream: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Self::stream_response(stream.py(), ChatResponseType::OpenAiResponsesStream, stream)
    }

    #[classmethod]
    fn anthropic_completion(_cls: &Bound<'_, PyType>, body: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: PyChatResponseInner::Buffered {
                response_type: ChatResponseType::AnthropicCompletion,
                body: value_from_python(body)?,
            },
        })
    }

    #[classmethod]
    fn anthropic_stream(_cls: &Bound<'_, PyType>, stream: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::stream_response(stream.py(), ChatResponseType::AnthropicStream, stream)
    }

    #[getter]
    fn response_type(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        response_type_object(py, self.response_type_inner())
    }

    #[getter]
    fn body(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.to_body(py)
    }

    #[getter]
    fn stream(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            PyChatResponseInner::Stream { stream, .. } => Ok(stream.clone_ref(py).into_any()),
            PyChatResponseInner::Buffered { .. } => Err(PyAttributeError::new_err(
                "buffered ChatResponse values do not have a stream",
            )),
        }
    }

    fn replace_body(&mut self, body: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner = match self.response_type_inner() {
            ChatResponseType::OpenAiCompletion => {
                let body = value_from_python(body)?;
                PyChatResponseInner::Buffered {
                    response_type: ChatResponseType::OpenAiCompletion,
                    body,
                }
            }
            ChatResponseType::OpenAiResponsesCompletion => {
                let body = value_from_python(body)?;
                PyChatResponseInner::Buffered {
                    response_type: ChatResponseType::OpenAiResponsesCompletion,
                    body,
                }
            }
            ChatResponseType::AnthropicCompletion => {
                let body = value_from_python(body)?;
                PyChatResponseInner::Buffered {
                    response_type: ChatResponseType::AnthropicCompletion,
                    body,
                }
            }
            ChatResponseType::OpenAiStream
            | ChatResponseType::OpenAiResponsesStream
            | ChatResponseType::AnthropicStream => {
                return Err(PyValueError::new_err(
                    "streaming ChatResponse values do not have a replaceable body",
                ));
            }
        };
        Ok(())
    }

    fn to_body(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            PyChatResponseInner::Buffered { body, .. } => value_to_python(py, body),
            PyChatResponseInner::Stream { .. } => Err(PyAttributeError::new_err(
                "streaming ChatResponse values do not have a buffered body",
            )),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ChatResponse(response_type='{}')",
            response_type_name(self.response_type_inner())
        )
    }
}

impl PyChatResponse {
    pub(crate) fn from_core(py: Python<'_>, response: ChatResponse) -> PyResult<Self> {
        let inner = match response {
            ChatResponse::OpenAiCompletion(response) => PyChatResponseInner::Buffered {
                response_type: ChatResponseType::OpenAiCompletion,
                body: response.into_body(),
            },
            ChatResponse::OpenAiStream(stream) => PyChatResponseInner::Stream {
                response_type: ChatResponseType::OpenAiStream,
                stream: Py::new(py, PyResponseStream::from_core_stream(stream))?,
            },
            ChatResponse::OpenAiResponsesCompletion(response) => PyChatResponseInner::Buffered {
                response_type: ChatResponseType::OpenAiResponsesCompletion,
                body: response.into_body(),
            },
            ChatResponse::OpenAiResponsesStream(stream) => PyChatResponseInner::Stream {
                response_type: ChatResponseType::OpenAiResponsesStream,
                stream: Py::new(py, PyResponseStream::from_core_stream(stream))?,
            },
            ChatResponse::AnthropicCompletion(response) => PyChatResponseInner::Buffered {
                response_type: ChatResponseType::AnthropicCompletion,
                body: response.into_body(),
            },
            ChatResponse::AnthropicStream(stream) => PyChatResponseInner::Stream {
                response_type: ChatResponseType::AnthropicStream,
                stream: Py::new(py, PyResponseStream::from_core_stream(stream))?,
            },
        };
        Ok(Self { inner })
    }

    pub(crate) fn take_core(&mut self, py: Python<'_>) -> PyResult<ChatResponse> {
        match &self.inner {
            PyChatResponseInner::Buffered {
                response_type,
                body,
            } => Ok(match response_type {
                ChatResponseType::OpenAiCompletion => ChatResponse::openai_completion(body.clone()),
                ChatResponseType::OpenAiResponsesCompletion => {
                    ChatResponse::openai_responses_completion(body.clone())
                }
                ChatResponseType::AnthropicCompletion => {
                    ChatResponse::anthropic_completion(body.clone())
                }
                ChatResponseType::OpenAiStream
                | ChatResponseType::OpenAiResponsesStream
                | ChatResponseType::AnthropicStream => {
                    return Err(PyRuntimeError::new_err(
                        "streaming response type stored without a stream",
                    ));
                }
            }),
            PyChatResponseInner::Stream {
                response_type,
                stream,
            } => {
                let stream = stream.bind(py).borrow().take_core_stream()?;
                Ok(match response_type {
                    ChatResponseType::OpenAiStream => ChatResponse::OpenAiStream(stream),
                    ChatResponseType::OpenAiResponsesStream => {
                        ChatResponse::OpenAiResponsesStream(stream)
                    }
                    ChatResponseType::AnthropicStream => ChatResponse::AnthropicStream(stream),
                    ChatResponseType::OpenAiCompletion
                    | ChatResponseType::OpenAiResponsesCompletion
                    | ChatResponseType::AnthropicCompletion => {
                        return Err(PyRuntimeError::new_err(
                            "buffered response type stored with a stream",
                        ));
                    }
                })
            }
        }
    }

    fn stream_response(
        py: Python<'_>,
        response_type: ChatResponseType,
        stream: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let stream = Py::new(py, PyResponseStream::new(stream.clone().unbind()))?;
        Ok(Self {
            inner: PyChatResponseInner::Stream {
                response_type,
                stream,
            },
        })
    }

    fn response_type_inner(&self) -> ChatResponseType {
        match &self.inner {
            PyChatResponseInner::Buffered { response_type, .. } => *response_type,
            PyChatResponseInner::Stream { response_type, .. } => *response_type,
        }
    }
}

struct PyResponseStreamSource {
    source: Py<PyAny>,
    iterator: Option<Py<PyAny>>,
    done: bool,
}

type BoxPyResponseStream = std::pin::Pin<Box<dyn Stream<Item = PyResult<Py<PyAny>>> + Send>>;

#[pyclass(name = "ChatResponseStream")]
pub(crate) struct PyResponseStream {
    stream: Arc<tokio::sync::Mutex<Option<BoxPyResponseStream>>>,
    taps: Arc<Mutex<Vec<Py<PyAny>>>>,
    maps: Arc<Mutex<Vec<Py<PyAny>>>>,
    on_complete: Arc<Mutex<Vec<Py<PyAny>>>>,
    consumed: Arc<AtomicBool>,
    completed: Arc<AtomicBool>,
}

impl PyResponseStream {
    fn new(source: Py<PyAny>) -> Self {
        Self::from_stream(stream_from_python_source(source))
    }

    fn from_stream(stream: BoxPyResponseStream) -> Self {
        Self {
            stream: Arc::new(tokio::sync::Mutex::new(Some(stream))),
            taps: Arc::new(Mutex::new(Vec::new())),
            maps: Arc::new(Mutex::new(Vec::new())),
            on_complete: Arc::new(Mutex::new(Vec::new())),
            consumed: Arc::new(AtomicBool::new(false)),
            completed: Arc::new(AtomicBool::new(false)),
        }
    }

    fn from_core_stream(stream: BoxResponseStream) -> Self {
        Self::from_stream(Box::pin(stream.map(|event| {
            Python::attach(|py| match event {
                Ok(StreamEvent::Json(value)) => value_to_python(py, &value),
                Ok(StreamEvent::Text(value)) => Ok(value.into_pyobject(py)?.unbind().into_any()),
                Err(error) => Err(py_core_error(error)),
            })
        })))
    }

    fn take_core_stream(&self) -> PyResult<BoxResponseStream> {
        if self.consumed.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(
                "ChatResponseStream has already been consumed",
            ));
        }
        let stream = Arc::clone(&self.stream);
        let taps = Arc::clone(&self.taps);
        let maps = Arc::clone(&self.maps);
        let on_complete = Arc::clone(&self.on_complete);
        let completed = Arc::clone(&self.completed);
        Ok(Box::pin(stream::unfold(
            (stream, taps, maps, on_complete, completed),
            |(stream, taps, maps, on_complete, completed)| async move {
                let event = next_stream_item_with_callbacks(
                    Arc::clone(&stream),
                    Arc::clone(&taps),
                    Arc::clone(&maps),
                    Arc::clone(&on_complete),
                    Arc::clone(&completed),
                )
                .await;
                event.map(|event| {
                    let event = match event {
                        Ok(event) => Python::attach(|py| stream_event_from_python(py, event)),
                        Err(error) => Err(error),
                    };
                    (
                        event.map_err(|error| {
                            switchyard_core::SwitchyardError::Processor(error.to_string())
                        }),
                        (stream, taps, maps, on_complete, completed),
                    )
                })
            },
        )))
    }
}

#[pymethods]
impl PyResponseStream {
    #[new]
    fn py_new(source: &Bound<'_, PyAny>) -> Self {
        Self::new(source.clone().unbind())
    }

    fn tap(slf: PyRef<'_, Self>, callback: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        push_callback(&slf.taps, callback)?;
        Ok(slf.into_pyobject(callback.py())?.unbind().into_any())
    }

    fn map(slf: PyRef<'_, Self>, callback: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        push_callback(&slf.maps, callback)?;
        Ok(slf.into_pyobject(callback.py())?.unbind().into_any())
    }

    fn on_complete(slf: PyRef<'_, Self>, callback: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        push_callback(&slf.on_complete, callback)?;
        Ok(slf.into_pyobject(callback.py())?.unbind().into_any())
    }

    fn __aiter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        if slf.consumed.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(
                "ChatResponseStream has already been consumed",
            ));
        }
        let py = slf.py();
        Ok(slf.into_pyobject(py)?.unbind().into_any())
    }

    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let stream = Arc::clone(&self.stream);
        let taps = Arc::clone(&self.taps);
        let maps = Arc::clone(&self.maps);
        let on_complete = Arc::clone(&self.on_complete);
        let completed = Arc::clone(&self.completed);

        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            match next_stream_item_with_callbacks(stream, taps, maps, on_complete, completed).await
            {
                Some(event) => event,
                None => Err(PyStopAsyncIteration::new_err(())),
            }
        })
    }

    fn __repr__(&self) -> &'static str {
        "ChatResponseStream()"
    }
}

fn push_callback(
    callbacks: &Arc<Mutex<Vec<Py<PyAny>>>>,
    callback: &Bound<'_, PyAny>,
) -> PyResult<()> {
    callbacks
        .lock()
        .map_err(|_| PyRuntimeError::new_err("ChatResponseStream callback lock is poisoned"))?
        .push(callback.clone().unbind());
    Ok(())
}

async fn next_stream_item(
    stream: Arc<tokio::sync::Mutex<Option<BoxPyResponseStream>>>,
) -> Option<PyResult<Py<PyAny>>> {
    let mut guard = stream.lock().await;
    match guard.as_mut() {
        Some(response_stream) => {
            let event = response_stream.next().await;
            if event.is_none() {
                *guard = None;
            }
            event
        }
        None => None,
    }
}

async fn next_stream_item_with_callbacks(
    stream: Arc<tokio::sync::Mutex<Option<BoxPyResponseStream>>>,
    taps: Arc<Mutex<Vec<Py<PyAny>>>>,
    maps: Arc<Mutex<Vec<Py<PyAny>>>>,
    on_complete: Arc<Mutex<Vec<Py<PyAny>>>>,
    completed: Arc<AtomicBool>,
) -> Option<PyResult<Py<PyAny>>> {
    match next_stream_item(stream).await {
        Some(Ok(event)) => {
            run_taps(taps, &event).await;
            Some(run_maps(maps, event).await)
        }
        Some(Err(error)) => Some(Err(error)),
        None => {
            run_completion_once(on_complete, completed).await;
            None
        }
    }
}

fn stream_from_python_source(source: Py<PyAny>) -> BoxPyResponseStream {
    Box::pin(stream::unfold(
        PyResponseStreamSource {
            source,
            iterator: None,
            done: false,
        },
        |mut state| async move {
            if state.done {
                return None;
            }
            let future = Python::attach(|py| {
                let iterator = match &state.iterator {
                    Some(iterator) => iterator.clone_ref(py),
                    None => {
                        let iterator = state.source.bind(py).call_method0("__aiter__")?.unbind();
                        state.iterator = Some(iterator.clone_ref(py));
                        iterator
                    }
                };
                let awaitable = iterator.bind(py).call_method0("__anext__")?;
                pyo3_async_runtimes::tokio::into_future(awaitable)
            });
            match future {
                Ok(future) => match future.await {
                    Ok(event) => Some((Ok(event), state)),
                    Err(error) if is_stop_async_iteration(&error) => None,
                    Err(error) => {
                        state.done = true;
                        Some((Err(error), state))
                    }
                },
                Err(error) => {
                    state.done = true;
                    Some((Err(error), state))
                }
            }
        },
    ))
}

fn stream_event_from_python(py: Python<'_>, event: Py<PyAny>) -> PyResult<StreamEvent> {
    let event = event.bind(py);
    if let Ok(value) = event.extract::<String>() {
        return Ok(StreamEvent::Text(value));
    }
    Ok(StreamEvent::Json(value_from_python(event)?))
}

async fn run_taps(callbacks: Arc<Mutex<Vec<Py<PyAny>>>>, event: &Py<PyAny>) {
    let snapshot = match clone_callbacks(&callbacks) {
        Ok(snapshot) => snapshot,
        Err(_) => return,
    };
    let mut failed = Vec::new();
    for (index, callback) in snapshot {
        if let Err(error) = call_python_callback(callback, event).await {
            tracing::warn!(
                error = %error,
                callback_index = index,
                "ChatResponseStream tap failed, quarantining"
            );
            failed.push(index);
        }
    }
    if failed.is_empty() {
        return;
    }
    if let Ok(mut callbacks) = callbacks.lock() {
        for index in failed.into_iter().rev() {
            if index < callbacks.len() {
                callbacks.remove(index);
            }
        }
    }
}

async fn run_maps(
    callbacks: Arc<Mutex<Vec<Py<PyAny>>>>,
    mut event: Py<PyAny>,
) -> PyResult<Py<PyAny>> {
    let callbacks = clone_callbacks(&callbacks)?;
    for (_, callback) in callbacks {
        event = call_python_callback(callback, &event).await?;
    }
    Ok(event)
}

async fn run_completion_once(callbacks: Arc<Mutex<Vec<Py<PyAny>>>>, completed: Arc<AtomicBool>) {
    if completed.swap(true, Ordering::AcqRel) {
        return;
    }
    let snapshot = match clone_callbacks(&callbacks) {
        Ok(snapshot) => snapshot,
        Err(_) => return,
    };
    for (index, callback) in snapshot {
        if let Err(error) = call_python_callback_no_args(callback).await {
            tracing::warn!(
                error = %error,
                callback_index = index,
                "ChatResponseStream completion callback failed"
            );
        }
    }
}

fn clone_callbacks(callbacks: &Arc<Mutex<Vec<Py<PyAny>>>>) -> PyResult<Vec<(usize, Py<PyAny>)>> {
    Python::attach(|py| {
        let callbacks = callbacks
            .lock()
            .map_err(|_| PyRuntimeError::new_err("ChatResponseStream callback lock is poisoned"))?;
        Ok(callbacks
            .iter()
            .enumerate()
            .map(|(index, callback)| (index, callback.clone_ref(py)))
            .collect::<Vec<_>>())
    })
}

async fn call_python_callback(callback: Py<PyAny>, arg: &Py<PyAny>) -> PyResult<Py<PyAny>> {
    let future = Python::attach(|py| {
        let result = callback.bind(py).call1((arg.clone_ref(py),))?;
        pyo3_async_runtimes::tokio::into_future(result)
    })?;
    future.await
}

async fn call_python_callback_no_args(callback: Py<PyAny>) -> PyResult<Py<PyAny>> {
    let future = Python::attach(|py| {
        let result = callback.bind(py).call0()?;
        pyo3_async_runtimes::tokio::into_future(result)
    })?;
    future.await
}

fn is_stop_async_iteration(error: &PyErr) -> bool {
    Python::attach(|py| error.is_instance_of::<PyStopAsyncIteration>(py))
}

fn response_type_name(response_type: ChatResponseType) -> &'static str {
    match response_type {
        ChatResponseType::OpenAiCompletion => "openai_completion",
        ChatResponseType::OpenAiStream => "openai_stream",
        ChatResponseType::OpenAiResponsesCompletion => "openai_responses_completion",
        ChatResponseType::OpenAiResponsesStream => "openai_responses_stream",
        ChatResponseType::AnthropicCompletion => "anthropic_completion",
        ChatResponseType::AnthropicStream => "anthropic_stream",
    }
}

fn response_type_variant_name(response_type: ChatResponseType) -> &'static str {
    match response_type {
        ChatResponseType::OpenAiCompletion => "OPENAI_COMPLETION",
        ChatResponseType::OpenAiStream => "OPENAI_STREAM",
        ChatResponseType::OpenAiResponsesCompletion => "OPENAI_RESPONSES_COMPLETION",
        ChatResponseType::OpenAiResponsesStream => "OPENAI_RESPONSES_STREAM",
        ChatResponseType::AnthropicCompletion => "ANTHROPIC_COMPLETION",
        ChatResponseType::AnthropicStream => "ANTHROPIC_STREAM",
    }
}

fn response_type_object(py: Python<'_>, response_type: ChatResponseType) -> PyResult<Py<PyAny>> {
    py.get_type::<PyChatResponseType>()
        .getattr(response_type_variant_name(response_type))
        .map(Bound::unbind)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyChatResponseType>()?;
    module.add_class::<PyChatResponse>()?;
    module.add_class::<PyResponseStream>()?;
    Ok(())
}
