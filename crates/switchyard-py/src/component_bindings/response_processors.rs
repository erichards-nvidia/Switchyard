// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for concrete response processors.

use std::sync::Arc;

use pyo3::prelude::*;
use switchyard_components::{IntakeResponseProcessor, StatsResponseProcessor};
use switchyard_core::ResponseProcessor;

use super::config::PyIntakeSinkConfig;
use super::stats::PyStatsAccumulator;
use crate::core_bindings::roles::PyResponseProcessor;
use crate::errors::py_core_error;

#[pyclass(
    name = "StatsResponseProcessor",
    extends = PyResponseProcessor,
    skip_from_py_object
)]
#[derive(Clone, Debug)]
pub(crate) struct PyStatsResponseProcessor {
    accumulator: PyStatsAccumulator,
}

#[pymethods]
impl PyStatsResponseProcessor {
    #[new]
    fn py_new(accumulator: PyRef<'_, PyStatsAccumulator>) -> PyClassInitializer<Self> {
        let accumulator = PyStatsAccumulator::from_core(accumulator.clone_core());
        let processor: Arc<dyn ResponseProcessor> =
            Arc::new(StatsResponseProcessor::new(accumulator.clone_core()));
        PyClassInitializer::from(PyResponseProcessor::from_native(processor))
            .add_subclass(Self { accumulator })
    }

    #[getter]
    fn accumulator(&self) -> PyStatsAccumulator {
        self.accumulator.clone()
    }

    fn get_endpoint(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let endpoint = py
            .import("switchyard.lib.endpoints.stats_endpoint")?
            .getattr("StatsEndpoint")?
            .call1((self.accumulator.clone(),))?;
        Ok(endpoint.unbind())
    }

    fn __repr__(&self) -> &'static str {
        "StatsResponseProcessor()"
    }
}

#[pyclass(
    name = "IntakeResponseProcessor",
    extends = PyResponseProcessor,
    skip_from_py_object
)]
#[derive(Clone, Debug)]
pub(crate) struct PyIntakeResponseProcessor {
    config: PyIntakeSinkConfig,
}

#[pymethods]
impl PyIntakeResponseProcessor {
    #[new]
    fn py_new(config: PyRef<'_, PyIntakeSinkConfig>) -> PyResult<PyClassInitializer<Self>> {
        let config = PyIntakeSinkConfig::from_core(config.clone_core());
        let processor: Arc<dyn ResponseProcessor> = Arc::new(
            IntakeResponseProcessor::with_http_sink(config.clone_core()).map_err(py_core_error)?,
        );
        Ok(
            PyClassInitializer::from(PyResponseProcessor::from_native(processor))
                .add_subclass(Self { config }),
        )
    }

    #[getter]
    fn config(&self) -> PyIntakeSinkConfig {
        self.config.clone()
    }

    fn __repr__(&self) -> &'static str {
        "IntakeResponseProcessor()"
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStatsResponseProcessor>()?;
    module.add_class::<PyIntakeResponseProcessor>()?;
    Ok(())
}
