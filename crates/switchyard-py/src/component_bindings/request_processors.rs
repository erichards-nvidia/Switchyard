// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for concrete request processors.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Serialize;
use switchyard_components::{
    tracking_enabled_from_env, IntakeRequestProcessor, RandomRoutingRequestProcessor,
    StatsRequestProcessor,
};
use switchyard_core::RequestProcessor;

use super::config::PyRandomRoutingProcessorConfig;
use crate::core_bindings::roles::PyRequestProcessor;
use crate::errors::py_core_error;
use crate::py_serde::value_to_python;

#[pyclass(
    name = "StatsRequestProcessor",
    extends = PyRequestProcessor,
    skip_from_py_object
)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PyStatsRequestProcessor;

#[pymethods]
impl PyStatsRequestProcessor {
    #[new]
    fn py_new() -> (Self, PyRequestProcessor) {
        let processor: Arc<dyn RequestProcessor> =
            Arc::new(StatsRequestProcessor::new(tracking_enabled_from_env()));
        (Self, PyRequestProcessor::from_native(processor))
    }

    fn __repr__(&self) -> &'static str {
        "StatsRequestProcessor()"
    }
}

#[pyclass(
    name = "IntakeRequestProcessor",
    extends = PyRequestProcessor,
    skip_from_py_object
)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PyIntakeRequestProcessor;

#[pymethods]
impl PyIntakeRequestProcessor {
    #[new]
    fn py_new() -> (Self, PyRequestProcessor) {
        let processor: Arc<dyn RequestProcessor> = Arc::new(IntakeRequestProcessor);
        (Self, PyRequestProcessor::from_native(processor))
    }

    fn __repr__(&self) -> &'static str {
        "IntakeRequestProcessor()"
    }
}

#[pyclass(
    name = "RandomRoutingRequestProcessor",
    extends = PyRequestProcessor,
    skip_from_py_object
)]
#[derive(Clone, Debug)]
pub(crate) struct PyRandomRoutingRequestProcessor {
    inner: Arc<RandomRoutingRequestProcessor>,
}

#[pymethods]
impl PyRandomRoutingRequestProcessor {
    #[new]
    fn py_new(
        config: PyRef<'_, PyRandomRoutingProcessorConfig>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let processor = Arc::new(
            RandomRoutingRequestProcessor::new(config.clone_core()).map_err(py_core_error)?,
        );
        let base: Arc<dyn RequestProcessor> = processor.clone();
        Ok(
            PyClassInitializer::from(PyRequestProcessor::from_native(base))
                .add_subclass(Self { inner: processor }),
        )
    }

    #[getter]
    fn config(&self) -> PyRandomRoutingProcessorConfig {
        PyRandomRoutingProcessorConfig::from_core(self.inner.config().clone())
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
