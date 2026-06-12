// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the components-v2 profile API.
//!
//! Two surfaces are exposed, mirroring the Rust trait split:
//!
//! - The erased serving surface — [`PyProfileConfigDocument`], [`PyProfileConfigPlan`],
//!   and [`PyProfileRunner`] — loads config files and runs any profile through the
//!   object-safe `ProfileRunner` contract. It is the right default for servers,
//!   launchers, and generic profile tables that only need `run()`.
//! - The typed per-profile surface (see [`typed`]) exposes each concrete profile's
//!   config, runtime, and processed-request type so Python can drive the full
//!   `build`/`run`/`process`/`rprocess` lifecycle and read profile-owned state such
//!   as a routing decision.
//!
//! In both surfaces the processed-request value stays strongly typed and
//! profile-owned; Python never receives a generic metadata dictionary in its place.

mod typed;

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use switchyard_components_v2::{
    parse_profile_config_path as parse_v2_profile_config_path,
    parse_profile_config_str as parse_v2_profile_config_str, ProfileConfigDocument,
    ProfileConfigFormat, ProfileConfigPlan, ProfileInput, ProfileRunner, RequestMetadata,
};
use switchyard_core::{LlmTargetId, ProfileId, SwitchyardError};

use crate::component_bindings::config::PyLlmTarget;
use crate::core_bindings::request::PyChatRequest;
use crate::core_bindings::response::PyChatResponse;
use crate::errors::py_core_error;

/// Parsed components-v2 profile config document.
#[pyclass(name = "ProfileConfigDocument", frozen, skip_from_py_object)]
#[derive(Clone, Debug)]
struct PyProfileConfigDocument {
    inner: ProfileConfigDocument,
}

#[pymethods]
impl PyProfileConfigDocument {
    /// Resolve endpoint/target references and validate profile-owned configs.
    fn resolve(&self) -> PyResult<PyProfileConfigPlan> {
        self.inner
            .resolve()
            .map(PyProfileConfigPlan::from_core)
            .map_err(py_core_error)
    }

    fn __repr__(&self) -> &'static str {
        "ProfileConfigDocument()"
    }
}

/// Resolved components-v2 profile config plan.
#[pyclass(name = "ProfileConfigPlan", frozen, skip_from_py_object)]
#[derive(Clone)]
struct PyProfileConfigPlan {
    inner: ProfileConfigPlan,
}

impl PyProfileConfigPlan {
    fn from_core(inner: ProfileConfigPlan) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyProfileConfigPlan {
    /// Return resolved profile IDs in deterministic order.
    fn profile_ids(&self) -> Vec<String> {
        self.inner
            .profile_ids()
            .map(|profile_id| profile_id.as_str().to_string())
            .collect()
    }

    /// Return resolved target IDs in deterministic order.
    fn target_ids(&self) -> Vec<String> {
        self.inner
            .targets()
            .map(|(target_id, _target)| target_id.as_str().to_string())
            .collect()
    }

    /// Return the serialized profile type for one profile ID, or `None`.
    fn profile_type(&self, profile_id: &str) -> PyResult<Option<String>> {
        let profile_id = parse_profile_id(profile_id)?;
        Ok(self
            .inner
            .profile_type(&profile_id)
            .map(std::borrow::ToOwned::to_owned))
    }

    /// Return a resolved target by ID, or `None`.
    fn target(&self, target_id: &str) -> PyResult<Option<PyLlmTarget>> {
        let target_id = parse_target_id(target_id)?;
        Ok(self
            .inner
            .target(&target_id)
            .cloned()
            .map(PyLlmTarget::from_core))
    }

    /// Build one profile runtime by profile ID.
    fn build_profile(&self, profile_id: &str) -> PyResult<PyProfileRunner> {
        let profile_id = parse_profile_id(profile_id)?;
        let runner = self
            .inner
            .build_profile(&profile_id)
            .map_err(py_core_error)?;
        Ok(PyProfileRunner::from_boxed(
            profile_id.as_str().to_string(),
            runner,
        ))
    }

    /// Build all profile runtimes in deterministic profile-ID order.
    fn build_profiles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let profiles = self.inner.build_profiles().map_err(py_core_error)?;
        let out = PyDict::new(py);
        for (profile_id, runner) in profiles {
            out.set_item(
                profile_id.as_str(),
                Py::new(
                    py,
                    PyProfileRunner::from_boxed(profile_id.as_str().to_string(), runner),
                )?,
            )?;
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!(
            "ProfileConfigPlan(profiles={}, targets={})",
            self.inner.profile_count(),
            self.inner.target_count(),
        )
    }
}

/// Object-safe components-v2 profile serving runtime.
#[pyclass(name = "ProfileRunner", frozen, skip_from_py_object)]
#[derive(Clone)]
struct PyProfileRunner {
    profile_id: String,
    inner: Arc<dyn ProfileRunner>,
}

impl PyProfileRunner {
    fn from_boxed(profile_id: String, runner: Box<dyn ProfileRunner>) -> Self {
        Self {
            profile_id,
            inner: Arc::from(runner),
        }
    }
}

#[pymethods]
impl PyProfileRunner {
    /// Profile ID this runner was built from.
    #[getter]
    fn profile_id(&self) -> String {
        self.profile_id.clone()
    }

    /// Execute the full profile-owned request lifecycle.
    fn run<'py>(
        &self,
        py: Python<'py>,
        request: PyRef<'_, PyChatRequest>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let runner = Arc::clone(&self.inner);
        let request = request.clone_core();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            // The erased runner is the metadata-free generic entry point used by
            // config plans and servers; callers that need to supply endpoint
            // metadata use the typed per-profile runtimes, whose `run`/`process`
            // accept a `metadata` argument.
            let response = runner
                .run(ProfileInput {
                    request,
                    metadata: RequestMetadata::default(),
                })
                .await
                .map_err(py_core_error)?;
            Python::attach(|py| {
                Py::new(py, PyChatResponse::from_core(py, response)?)
                    .map(|response| response.into_any())
            })
        })
    }

    fn __repr__(&self) -> String {
        format!("ProfileRunner(profile_id={:?})", self.profile_id)
    }
}

/// Parse a components-v2 profile config string.
#[pyfunction(name = "parse_profile_config_str")]
#[pyo3(signature = (input, format = "yaml"))]
fn py_parse_profile_config_str(input: &str, format: &str) -> PyResult<PyProfileConfigDocument> {
    let format = profile_config_format_from_str(format)?;
    parse_v2_profile_config_str(input, format)
        .map(|inner| PyProfileConfigDocument { inner })
        .map_err(py_core_error)
}

/// Parse a components-v2 profile config file, inferring the format from extension.
#[pyfunction(name = "parse_profile_config_path")]
fn py_parse_profile_config_path(path: PathBuf) -> PyResult<PyProfileConfigDocument> {
    parse_v2_profile_config_path(path)
        .map(|inner| PyProfileConfigDocument { inner })
        .map_err(py_core_error)
}

/// Parse and resolve a components-v2 profile config file.
#[pyfunction]
fn load_profile_config(path: PathBuf) -> PyResult<PyProfileConfigPlan> {
    parse_v2_profile_config_path(path)
        .and_then(|document| document.resolve())
        .map(PyProfileConfigPlan::from_core)
        .map_err(py_core_error)
}

fn profile_config_format_from_str(raw: &str) -> PyResult<ProfileConfigFormat> {
    match raw {
        "json" => Ok(ProfileConfigFormat::Json),
        "toml" => Ok(ProfileConfigFormat::Toml),
        "yaml" | "yml" => Ok(ProfileConfigFormat::Yaml),
        other => Err(PyValueError::new_err(format!(
            "unknown profile config format {other:?}; expected 'yaml', 'json', or 'toml'"
        ))),
    }
}

fn parse_profile_id(value: &str) -> PyResult<ProfileId> {
    ProfileId::new(value).map_err(|error| py_core_error(SwitchyardError::from(error)))
}

fn parse_target_id(value: &str) -> PyResult<LlmTargetId> {
    LlmTargetId::new(value).map_err(|error| py_core_error(SwitchyardError::from(error)))
}

/// Registers profile bindings with the native Python module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyProfileConfigDocument>()?;
    module.add_class::<PyProfileConfigPlan>()?;
    module.add_class::<PyProfileRunner>()?;
    module.add_function(wrap_pyfunction!(py_parse_profile_config_str, module)?)?;
    module.add_function(wrap_pyfunction!(py_parse_profile_config_path, module)?)?;
    module.add_function(wrap_pyfunction!(load_profile_config, module)?)?;
    typed::register(module)?;
    Ok(())
}
