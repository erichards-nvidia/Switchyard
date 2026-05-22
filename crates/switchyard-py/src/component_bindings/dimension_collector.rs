// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the dimension-collector context-signal layer.
//!
//! Exposes:
//!
//! * `DimensionScore` — one scorer's output (name + score + signal).
//! * `ContextSignals` — the aggregate stamped into `ProxyContext`
//!   (dimensions tuple + token-count estimate + agentic scalar).
//! * `ScoringConfig` — keyword lists + token-count thresholds.
//! * `DimensionCollector` — `RequestProcessor` subclass that runs the
//!   15 scorers and stamps `ContextSignals` into the context.
//! * `get_context_signals(ctx)` — Python-facing reader so estimators
//!   built on top (LLM classifier, future rules estimator) can pick up
//!   the stamped signals.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyList;
use switchyard_components::{
    dimension_collector::{ContextSignals, DimensionScore, Keywords, ScoringConfig},
    DimensionCollector,
};
use switchyard_core::RequestProcessor;

use crate::core_bindings::context::PyProxyContext;
use crate::core_bindings::roles::PyRequestProcessor;

/// One scorer's output as a Python-visible record.
#[pyclass(name = "DimensionScore", frozen, skip_from_py_object)]
#[derive(Clone, Debug)]
pub(crate) struct PyDimensionScore {
    inner: DimensionScore,
}

#[pymethods]
impl PyDimensionScore {
    #[getter]
    fn name(&self) -> &'static str {
        self.inner.name
    }

    #[getter]
    fn score(&self) -> f32 {
        self.inner.score
    }

    #[getter]
    fn signal(&self) -> Option<&str> {
        self.inner.signal.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "DimensionScore(name={:?}, score={}, signal={:?})",
            self.inner.name, self.inner.score, self.inner.signal,
        )
    }
}

impl PyDimensionScore {
    fn from_core(inner: DimensionScore) -> Self {
        Self { inner }
    }
}

/// Aggregate context-signal record stamped by [`PyDimensionCollector`].
#[pyclass(name = "ContextSignals", frozen, skip_from_py_object)]
#[derive(Clone, Debug)]
pub(crate) struct PyContextSignals {
    inner: ContextSignals,
}

#[pymethods]
impl PyContextSignals {
    /// The 15 scored dimensions in canonical order.
    #[getter]
    fn dimensions(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let items: Vec<Py<PyDimensionScore>> = self
            .inner
            .dimensions
            .iter()
            .map(|dim| Py::new(py, PyDimensionScore::from_core(dim.clone())))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, items)?.unbind())
    }

    /// Estimated input-token count (`chars / 4` heuristic for now).
    #[getter]
    fn token_count_estimate(&self) -> u32 {
        self.inner.token_count_estimate
    }

    /// Standalone agentic scalar `[0.0, 1.0]` from `score_agentic_task`.
    #[getter]
    fn agentic_score(&self) -> f32 {
        self.inner.agentic_score
    }

    fn __repr__(&self) -> String {
        format!(
            "ContextSignals(dimensions=<{} items>, token_count_estimate={}, agentic_score={})",
            self.inner.dimensions.len(),
            self.inner.token_count_estimate,
            self.inner.agentic_score,
        )
    }
}

impl PyContextSignals {
    fn from_core(inner: ContextSignals) -> Self {
        Self { inner }
    }
}

/// Python-facing scoring config; keyword lists are lower-cased on the way in.
#[pyclass(name = "ScoringConfig", skip_from_py_object)]
#[derive(Clone, Debug, Default)]
pub(crate) struct PyScoringConfig {
    inner: ScoringConfig,
}

#[pymethods]
impl PyScoringConfig {
    #[new]
    #[pyo3(signature = (
        token_count_short = 50,
        token_count_long = 500,
        code_keywords = vec![],
        reasoning_keywords = vec![],
        simple_keywords = vec![],
        technical_keywords = vec![],
        creative_keywords = vec![],
        imperative_verbs = vec![],
        constraint_indicators = vec![],
        output_format_keywords = vec![],
        reference_keywords = vec![],
        negation_keywords = vec![],
        domain_specific_keywords = vec![],
        agentic_task_keywords = vec![],
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        token_count_short: u32,
        token_count_long: u32,
        code_keywords: Vec<String>,
        reasoning_keywords: Vec<String>,
        simple_keywords: Vec<String>,
        technical_keywords: Vec<String>,
        creative_keywords: Vec<String>,
        imperative_verbs: Vec<String>,
        constraint_indicators: Vec<String>,
        output_format_keywords: Vec<String>,
        reference_keywords: Vec<String>,
        negation_keywords: Vec<String>,
        domain_specific_keywords: Vec<String>,
        agentic_task_keywords: Vec<String>,
    ) -> Self {
        let inner = ScoringConfig {
            token_count: switchyard_components::dimension_collector::TokenCountThresholds {
                short: token_count_short,
                long: token_count_long,
            },
            code_keywords: Keywords::new(code_keywords),
            reasoning_keywords: Keywords::new(reasoning_keywords),
            simple_keywords: Keywords::new(simple_keywords),
            technical_keywords: Keywords::new(technical_keywords),
            creative_keywords: Keywords::new(creative_keywords),
            imperative_verbs: Keywords::new(imperative_verbs),
            constraint_indicators: Keywords::new(constraint_indicators),
            output_format_keywords: Keywords::new(output_format_keywords),
            reference_keywords: Keywords::new(reference_keywords),
            negation_keywords: Keywords::new(negation_keywords),
            domain_specific_keywords: Keywords::new(domain_specific_keywords),
            agentic_task_keywords: Keywords::new(agentic_task_keywords),
        };
        Self { inner }
    }

    fn __repr__(&self) -> String {
        format!(
            "ScoringConfig(token_count_short={}, token_count_long={})",
            self.inner.token_count.short, self.inner.token_count.long,
        )
    }
}

impl PyScoringConfig {
    fn clone_core(&self) -> ScoringConfig {
        self.inner.clone()
    }
}

/// `RequestProcessor` subclass that runs the dimension collector.
#[pyclass(
    name = "DimensionCollector",
    extends = PyRequestProcessor,
    skip_from_py_object
)]
#[derive(Clone, Debug)]
pub(crate) struct PyDimensionCollector;

#[pymethods]
impl PyDimensionCollector {
    #[new]
    #[pyo3(signature = (config = None))]
    fn py_new(config: Option<PyRef<'_, PyScoringConfig>>) -> PyClassInitializer<Self> {
        let scoring = config.map(|cfg| cfg.clone_core()).unwrap_or_default();
        let processor: Arc<dyn RequestProcessor> = Arc::new(DimensionCollector::new(scoring));
        PyClassInitializer::from(PyRequestProcessor::from_native(processor)).add_subclass(Self)
    }

    fn __repr__(&self) -> &'static str {
        "DimensionCollector()"
    }
}

/// Returns the `ContextSignals` stamped by a `DimensionCollector` run.
///
/// Mirrors the Python idiom `ctx.metadata.get("context_signals")` from
/// the deleted Python implementation, but uses the typed extension bag
/// so consumers don't pay for the dict round-trip.
#[pyfunction]
fn get_context_signals(ctx: PyRef<'_, PyProxyContext>) -> PyResult<Option<PyContextSignals>> {
    Ok(ctx
        .get_cloned::<ContextSignals>()?
        .map(PyContextSignals::from_core))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDimensionScore>()?;
    module.add_class::<PyContextSignals>()?;
    module.add_class::<PyScoringConfig>()?;
    module.add_class::<PyDimensionCollector>()?;
    module.add_function(wrap_pyfunction!(get_context_signals, module)?)?;
    Ok(())
}
