// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed per-profile bindings for the components-v2 profile API.
//!
//! `ProfileHooks` is not object-safe — each profile fixes its own associated
//! `ProcessedRequest` type — so a generic `dyn` binding cannot expose the hook
//! lifecycle without erasing that state. Instead, [`bind_profile!`] generates one
//! `#[pyclass]` trio (config, runtime, processed request) per concrete profile,
//! keeping the processed-request value strongly typed and profile-owned in Python.
//!
//! Standalone Python calls accept optional [`PyProfileRequestMetadata`],
//! defaulting to empty metadata. That mirrors the Rust server path without
//! forcing callers that do not need metadata to learn another parameter.
//!
//! The list of `bind_profile!` invocations below is the binding-side counterpart
//! to the `profile_types!` registry in `switchyard-components-v2`. The two must
//! stay in sync; `tests/test_switchyard_rust_profile_bindings.py` guards the set.

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use serde::Serialize;
use switchyard_components_v2::{
    LatencyServiceProcessedRequest, LatencyServiceProfile, LatencyServiceProfileConfig,
    NoopProfile, NoopProfileConfig, PassthroughProfile, PassthroughProfileConfig, ProfileInput,
    RandomRoutingProcessedRequest, RandomRoutingProfile, RandomRoutingProfileConfig,
    RequestMetadata,
};
use switchyard_core::RequestId;

use crate::component_bindings::config::PyLlmTarget;
use crate::core_bindings::request::{request_type_from_python, request_type_object, PyChatRequest};
use crate::errors::py_core_error;
use crate::py_serde::value_to_python;

/// Endpoint-style metadata for direct Python profile calls.
#[pyclass(name = "ProfileRequestMetadata", frozen, skip_from_py_object)]
#[derive(Clone, Default)]
pub(crate) struct PyProfileRequestMetadata {
    inner: RequestMetadata,
}

impl PyProfileRequestMetadata {
    fn from_core(inner: RequestMetadata) -> Self {
        Self { inner }
    }

    fn clone_core(&self) -> RequestMetadata {
        self.inner.clone()
    }
}

#[pymethods]
impl PyProfileRequestMetadata {
    #[new]
    #[pyo3(signature = (request_id=None, inbound_format=None, headers=None))]
    fn new(
        request_id: Option<String>,
        inbound_format: Option<&Bound<'_, PyAny>>,
        headers: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: RequestMetadata {
                request_id: parse_request_id(request_id)?,
                inbound_format: inbound_format
                    .filter(|value| !value.is_none())
                    .map(request_type_from_python)
                    .transpose()?,
                headers: match headers {
                    Some(headers) if !headers.is_none() => metadata_headers_from_python(headers)?,
                    _ => BTreeMap::new(),
                },
            },
        })
    }

    /// Build metadata from headers, inferring `request_id` from `x-request-id`.
    #[classmethod]
    #[pyo3(signature = (headers, inbound_format=None))]
    fn from_headers(
        _cls: &Bound<'_, PyType>,
        headers: &Bound<'_, PyAny>,
        inbound_format: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let headers = metadata_headers_from_python(headers)?;
        let request_id = headers
            .get("x-request-id")
            .and_then(|values| values.first())
            .cloned();
        Ok(Self {
            inner: RequestMetadata {
                request_id: parse_request_id(request_id)?,
                inbound_format: inbound_format
                    .filter(|value| !value.is_none())
                    .map(request_type_from_python)
                    .transpose()?,
                headers,
            },
        })
    }

    #[getter]
    fn request_id(&self) -> Option<String> {
        self.inner
            .request_id
            .as_ref()
            .map(|request_id| request_id.as_str().to_string())
    }

    #[getter]
    fn inbound_format(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .inbound_format
            .map(|request_type| request_type_object(py, request_type))
            .transpose()
    }

    #[getter]
    fn headers(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_python(
            py,
            &serde_json::to_value(&self.inner.headers)
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        )
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("request_id", self.request_id())?;
        dict.set_item(
            "inbound_format",
            self.inner
                .inbound_format
                .map(crate::core_bindings::request::request_type_name),
        )?;
        dict.set_item("headers", self.headers(py)?)?;
        Ok(dict.unbind().into_any())
    }

    fn __repr__(&self) -> String {
        format!("ProfileRequestMetadata(request_id={:?})", self.request_id())
    }
}

/// Rust-owned request input for direct Python profile calls.
#[pyclass(name = "ProfileInput", frozen, skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PyProfileInput {
    inner: ProfileInput,
}

#[pymethods]
impl PyProfileInput {
    #[new]
    #[pyo3(signature = (request, metadata=None))]
    fn new(
        request: PyRef<'_, PyChatRequest>,
        metadata: Option<PyRef<'_, PyProfileRequestMetadata>>,
    ) -> Self {
        Self {
            inner: ProfileInput {
                request: request.clone_core(),
                metadata: metadata_to_core(metadata),
            },
        }
    }

    /// Provider-neutral chat request carried by this profile input.
    #[getter]
    fn request(&self) -> PyChatRequest {
        PyChatRequest::from_core(self.inner.request.clone())
    }

    /// Endpoint-style metadata carried by this profile input.
    #[getter]
    fn metadata(&self) -> PyProfileRequestMetadata {
        PyProfileRequestMetadata::from_core(self.inner.metadata.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "ProfileInput(request_model={:?}, request_id={:?})",
            self.inner.request.model(),
            self.inner
                .metadata
                .request_id
                .as_ref()
                .map(|request_id| request_id.as_str())
        )
    }
}

/// Generates the `#[pyclass]` config/runtime/processed trio for one profile.
///
/// The uniform lifecycle (`build`, `run`, `process`, `rprocess`, `request`) is
/// generated identically for every profile; only the bespoke bits vary per
/// invocation: the config constructor `fields`, how to reach the prepared
/// `request` inside the processed value, and any profile-specific `getters`
/// (serialized state such as a routing `decision` or `selected` target).
macro_rules! bind_profile {
    (
        config_ty: $config_ty:ident,
        config_py: $config_py:ident,
        config_name: $config_name:literal,
        runtime_ty: $runtime_ty:ident,
        runtime_py: $runtime_py:ident,
        runtime_name: $runtime_name:literal,
        processed_ty: $processed_ty:ident,
        processed_py: $processed_py:ident,
        processed_name: $processed_name:literal,
        request: |$req_self:ident| $request_expr:expr,
        metadata: |$meta_self:ident| $metadata_expr:expr,
        fields: { $( { $fname:ident : $fty:ty $(= $fdefault:expr)? => $fkind:ident => $fret:ty } ),* $(,)? },
        getters: { $( $gname:ident -> $gret:ty : |$g_self:ident, $g_py:ident| $gexpr:expr , )* } $(,)?
    ) => {
        #[doc = concat!("Python wrapper for the `", $config_name, "` profile config.")]
        #[pyclass(name = $config_name, frozen, skip_from_py_object)]
        #[derive(Clone)]
        pub(crate) struct $config_py {
            inner: $config_ty,
        }

        #[pymethods]
        impl $config_py {
            #[new]
            #[pyo3(signature = ( $( $fname $(= $fdefault)? ),* ))]
            fn new( $( $fname : $fty ),* ) -> Self {
                Self {
                    inner: $config_ty {
                        $( $fname : bind_profile!(@field_value $fkind $fname) ),*
                    },
                }
            }

            /// Build this config into its typed runtime profile.
            fn build(&self) -> PyResult<$runtime_py> {
                let runtime =
                    <$config_ty as ::switchyard_components_v2::ProfileConfig>::build(&self.inner)
                        .map_err(py_core_error)?;
                Ok($runtime_py {
                    inner: Arc::new(runtime),
                })
            }

            $(
                #[getter]
                fn $fname(&self) -> $fret {
                    bind_profile!(@field_get $fkind self $fname)
                }
            )*

            /// Return the resolved config as a plain Python dictionary.
            fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                let value = ::serde_json::to_value(&self.inner).map_err(|error| {
                    ::pyo3::exceptions::PyValueError::new_err(format!(
                        "failed to serialize {} config: {error}",
                        $config_name
                    ))
                })?;
                crate::py_serde::value_to_python(py, &value)
            }

            fn __repr__(&self) -> &'static str {
                concat!($config_name, "()")
            }
        }

        #[doc = concat!("Python wrapper for the `", $runtime_name, "` runtime profile.")]
        #[pyclass(name = $runtime_name, frozen, skip_from_py_object)]
        #[derive(Clone)]
        pub(crate) struct $runtime_py {
            inner: Arc<$runtime_ty>,
        }

        #[pymethods]
        impl $runtime_py {
            /// Execute the full profile lifecycle and return the final response.
            #[pyo3(signature = (request, metadata=None))]
            fn run<'py>(
                &self,
                py: Python<'py>,
                request: PyRef<'_, crate::core_bindings::request::PyChatRequest>,
                metadata: Option<PyRef<'_, PyProfileRequestMetadata>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let profile = Arc::clone(&self.inner);
                let input = ProfileInput {
                    request: request.clone_core(),
                    metadata: metadata_to_core(metadata),
                };
                pyo3_async_runtimes::tokio::future_into_py(py, async move {
                    let response = ::switchyard_components_v2::Profile::run(&*profile, input)
                        .await
                        .map_err(py_core_error)?;
                    Python::attach(|py| {
                        Py::new(
                            py,
                            crate::core_bindings::response::PyChatResponse::from_core(py, response)?,
                        )
                        .map(|response| response.into_any())
                    })
                })
            }

            /// Run the request-side hook and return the profile-owned processed request.
            #[pyo3(signature = (request, metadata=None))]
            fn process<'py>(
                &self,
                py: Python<'py>,
                request: PyRef<'_, crate::core_bindings::request::PyChatRequest>,
                metadata: Option<PyRef<'_, PyProfileRequestMetadata>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let profile = Arc::clone(&self.inner);
                let input = ProfileInput {
                    request: request.clone_core(),
                    metadata: metadata_to_core(metadata),
                };
                pyo3_async_runtimes::tokio::future_into_py(py, async move {
                    let processed =
                        ::switchyard_components_v2::ProfileHooks::process(&*profile, input)
                            .await
                            .map_err(py_core_error)?;
                    Python::attach(|py| {
                        Py::new(py, $processed_py { inner: Arc::new(processed) })
                            .map(|processed| processed.into_any())
                    })
                })
            }

            /// Run the response-side hook against a processed request and backend response.
            fn rprocess<'py>(
                &self,
                py: Python<'py>,
                processed: PyRef<'_, $processed_py>,
                mut response: PyRefMut<'_, crate::core_bindings::response::PyChatResponse>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let profile = Arc::clone(&self.inner);
                let processed = Arc::clone(&processed.inner);
                let response = response.take_core(py)?;
                pyo3_async_runtimes::tokio::future_into_py(py, async move {
                    let out = ::switchyard_components_v2::ProfileHooks::rprocess(
                        &*profile, &*processed, response,
                    )
                    .await
                    .map_err(py_core_error)?;
                    Python::attach(|py| {
                        Py::new(
                            py,
                            crate::core_bindings::response::PyChatResponse::from_core(py, out)?,
                        )
                        .map(|response| response.into_any())
                    })
                })
            }

            fn __repr__(&self) -> &'static str {
                concat!($runtime_name, "()")
            }
        }

        #[doc = concat!("Python wrapper for the `", $processed_name, "` processed request.")]
        #[pyclass(name = $processed_name, frozen, skip_from_py_object)]
        pub(crate) struct $processed_py {
            inner: Arc<$processed_ty>,
        }

        #[pymethods]
        impl $processed_py {
            /// Prepared request the profile would send to its backend.
            #[getter]
            fn request(&self) -> crate::core_bindings::request::PyChatRequest {
                let $req_self = &*self.inner;
                crate::core_bindings::request::PyChatRequest::from_core(($request_expr).clone())
            }

            /// Metadata carried with the profile-owned processed request.
            #[getter]
            fn metadata(&self) -> PyProfileRequestMetadata {
                let $meta_self = &*self.inner;
                PyProfileRequestMetadata::from_core(($metadata_expr).clone())
            }

            $(
                #[getter]
                fn $gname(&self, $g_py: Python<'_>) -> $gret {
                    let $g_self = &*self.inner;
                    $gexpr
                }
            )*

            fn __repr__(&self) -> &'static str {
                concat!($processed_name, "()")
            }
        }
    };

    (@field_value target $name:ident) => { $name.clone_core() };
    (@field_value targets $name:ident) => {
        $name.iter().map(|target| target.clone_core()).collect()
    };
    (@field_value scalar $name:ident) => { $name };
    (@field_get target $self:ident $name:ident) => {
        PyLlmTarget::from_core($self.inner.$name.clone())
    };
    (@field_get targets $self:ident $name:ident) => {
        $self.inner.$name.iter().cloned().map(PyLlmTarget::from_core).collect()
    };
    (@field_get scalar $self:ident $name:ident) => {
        $self.inner.$name.clone()
    };
}

fn metadata_to_core(metadata: Option<PyRef<'_, PyProfileRequestMetadata>>) -> RequestMetadata {
    metadata
        .map(|metadata| metadata.clone_core())
        .unwrap_or_default()
}

fn state_to_python<T: Serialize>(
    py: Python<'_>,
    value: &T,
    type_name: &str,
) -> PyResult<Py<PyAny>> {
    let value = serde_json::to_value(value).map_err(|error| {
        PyValueError::new_err(format!("failed to serialize {type_name}: {error}"))
    })?;
    value_to_python(py, &value)
}

fn parse_request_id(request_id: Option<String>) -> PyResult<Option<RequestId>> {
    request_id
        .map(RequestId::new)
        .transpose()
        .map_err(|error| PyValueError::new_err(format!("invalid request_id: {error}")))
}

fn metadata_headers_from_python(
    headers: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<String, Vec<String>>> {
    let dict = PyDict::new(headers.py());
    dict.call_method1("update", (headers,))?;
    let mut out = BTreeMap::<String, Vec<String>>::new();
    for (key, value) in dict.iter() {
        let key = key.extract::<String>()?.to_ascii_lowercase();
        let values = metadata_header_values_from_python(&value)?;
        out.entry(key).or_default().extend(values);
    }
    Ok(out)
}

fn metadata_header_values_from_python(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if let Ok(value) = value.extract::<String>() {
        return Ok(vec![value]);
    }
    value.extract::<Vec<String>>().map_err(|_| {
        PyTypeError::new_err(
            "ProfileRequestMetadata headers must map strings to strings or lists of strings",
        )
    })
}

bind_profile! {
    config_ty: PassthroughProfileConfig,
    config_py: PyPassthroughProfileConfig,
    config_name: "PassthroughProfileConfig",
    runtime_ty: PassthroughProfile,
    runtime_py: PyPassthroughProfile,
    runtime_name: "PassthroughProfile",
    processed_ty: ProfileInput,
    processed_py: PyPassthroughProcessedRequest,
    processed_name: "PassthroughProcessedRequest",
    request: |input| input.request,
    metadata: |input| input.metadata,
    fields: {
        { target : PyRef<'_, PyLlmTarget> => target => PyLlmTarget },
    },
    getters: {},
}

bind_profile! {
    config_ty: RandomRoutingProfileConfig,
    config_py: PyRandomRoutingProfileConfig,
    config_name: "RandomRoutingProfileConfig",
    runtime_ty: RandomRoutingProfile,
    runtime_py: PyRandomRoutingProfile,
    runtime_name: "RandomRoutingProfile",
    processed_ty: RandomRoutingProcessedRequest,
    processed_py: PyRandomRoutingProcessedRequest,
    processed_name: "RandomRoutingProcessedRequest",
    request: |processed| processed.profile_input.request,
    metadata: |processed| processed.profile_input.metadata,
    fields: {
        { strong : PyRef<'_, PyLlmTarget> => target => PyLlmTarget },
        { weak : PyRef<'_, PyLlmTarget> => target => PyLlmTarget },
        { strong_probability : f64 = 0.5 => scalar => f64 },
        { rng_seed : Option<u64> = None => scalar => Option<u64> },
    },
    getters: {
        decision -> PyResult<Py<PyAny>> : |processed, py| state_to_python(
            py,
            &processed.decision,
            "RandomRoutingProcessedRequest.decision",
        ),
    },
}

bind_profile! {
    config_ty: LatencyServiceProfileConfig,
    config_py: PyLatencyServiceProfileConfig,
    config_name: "LatencyServiceProfileConfig",
    runtime_ty: LatencyServiceProfile,
    runtime_py: PyLatencyServiceProfile,
    runtime_name: "LatencyServiceProfile",
    processed_ty: LatencyServiceProcessedRequest,
    processed_py: PyLatencyServiceProcessedRequest,
    processed_name: "LatencyServiceProcessedRequest",
    request: |processed| processed.profile_input.request,
    metadata: |processed| processed.profile_input.metadata,
    fields: {
        { latency_service_url : String => scalar => String },
        { targets : Vec<PyRef<'_, PyLlmTarget>> => targets => Vec<PyLlmTarget> },
        { poll_timeout_secs : f64 = 5.0 => scalar => f64 },
        { max_retries : usize = 2 => scalar => usize },
    },
    getters: {
        selected -> PyResult<Py<PyAny>> : |processed, py| state_to_python(
            py,
            &processed.selected,
            "LatencyServiceProcessedRequest.selected",
        ),
    },
}

bind_profile! {
    config_ty: NoopProfileConfig,
    config_py: PyNoopProfileConfig,
    config_name: "NoopProfileConfig",
    runtime_ty: NoopProfile,
    runtime_py: PyNoopProfile,
    runtime_name: "NoopProfile",
    processed_ty: ProfileInput,
    processed_py: PyNoopProcessedRequest,
    processed_name: "NoopProcessedRequest",
    request: |input| input.request,
    metadata: |input| input.metadata,
    fields: {},
    getters: {},
}

/// Registers the typed per-profile bindings with the native Python module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyProfileRequestMetadata>()?;
    module.add_class::<PyProfileInput>()?;

    module.add_class::<PyPassthroughProfileConfig>()?;
    module.add_class::<PyPassthroughProfile>()?;
    module.add_class::<PyPassthroughProcessedRequest>()?;

    module.add_class::<PyRandomRoutingProfileConfig>()?;
    module.add_class::<PyRandomRoutingProfile>()?;
    module.add_class::<PyRandomRoutingProcessedRequest>()?;

    module.add_class::<PyLatencyServiceProfileConfig>()?;
    module.add_class::<PyLatencyServiceProfile>()?;
    module.add_class::<PyLatencyServiceProcessedRequest>()?;

    module.add_class::<PyNoopProfileConfig>()?;
    module.add_class::<PyNoopProfile>()?;
    module.add_class::<PyNoopProcessedRequest>()?;
    Ok(())
}
