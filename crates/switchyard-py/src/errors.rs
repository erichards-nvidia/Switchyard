// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error mapping helpers for PyO3 bindings.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use switchyard_core::SwitchyardError;
use switchyard_translation::TranslationError;

/// Converts translation crate errors into Python `ValueError`s with stable context.
pub(crate) fn py_translation_error(error: TranslationError) -> PyErr {
    PyValueError::new_err(format!("{}: {}", error.kind(), error))
}

/// Converts core Switchyard errors into Python runtime errors.
pub(crate) fn py_core_error(error: SwitchyardError) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
