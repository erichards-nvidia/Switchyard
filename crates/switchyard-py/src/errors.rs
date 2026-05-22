// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error mapping helpers for PyO3 bindings.

use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use switchyard_core::SwitchyardError;
use switchyard_translation::TranslationError;

create_exception!(_switchyard_rust, SwitchyardRuntimeError, PyRuntimeError);
create_exception!(
    _switchyard_rust,
    SwitchyardConfigError,
    SwitchyardRuntimeError
);
create_exception!(
    _switchyard_rust,
    SwitchyardInvalidIdError,
    SwitchyardRuntimeError
);
create_exception!(
    _switchyard_rust,
    SwitchyardDuplicateRegistrationError,
    SwitchyardRuntimeError
);
create_exception!(
    _switchyard_rust,
    SwitchyardModelNotFoundError,
    SwitchyardRuntimeError
);
create_exception!(
    _switchyard_rust,
    SwitchyardUnsupportedRequestTypeError,
    SwitchyardRuntimeError
);
create_exception!(
    _switchyard_rust,
    SwitchyardProcessorError,
    SwitchyardRuntimeError
);
create_exception!(
    _switchyard_rust,
    SwitchyardBackendError,
    SwitchyardRuntimeError
);
create_exception!(
    _switchyard_rust,
    SwitchyardUpstreamError,
    SwitchyardRuntimeError
);

/// Converts translation crate errors into Python `ValueError`s with stable context.
pub(crate) fn py_translation_error(error: TranslationError) -> PyErr {
    PyValueError::new_err(format!("{}: {}", error.kind(), error))
}

/// Converts core Switchyard errors into typed Python runtime errors.
pub(crate) fn py_core_error(error: SwitchyardError) -> PyErr {
    let message = error.to_string();
    match error {
        SwitchyardError::InvalidConfig(_) => SwitchyardConfigError::new_err(message),
        SwitchyardError::InvalidId(_) => SwitchyardInvalidIdError::new_err(message),
        SwitchyardError::DuplicateRegistration { .. } => {
            SwitchyardDuplicateRegistrationError::new_err(message)
        }
        SwitchyardError::ModelNotFound { .. } => SwitchyardModelNotFoundError::new_err(message),
        SwitchyardError::UnsupportedRequestType { .. } => {
            SwitchyardUnsupportedRequestTypeError::new_err(message)
        }
        SwitchyardError::Processor(_) => SwitchyardProcessorError::new_err(message),
        SwitchyardError::Backend(_) => SwitchyardBackendError::new_err(message),
        SwitchyardError::Upstream(_) => SwitchyardUpstreamError::new_err(message),
        SwitchyardError::Other(_) => SwitchyardRuntimeError::new_err(message),
    }
}

/// Registers typed exception classes in the native extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add(
        "SwitchyardRuntimeError",
        py.get_type::<SwitchyardRuntimeError>(),
    )?;
    module.add(
        "SwitchyardConfigError",
        py.get_type::<SwitchyardConfigError>(),
    )?;
    module.add(
        "SwitchyardInvalidIdError",
        py.get_type::<SwitchyardInvalidIdError>(),
    )?;
    module.add(
        "SwitchyardDuplicateRegistrationError",
        py.get_type::<SwitchyardDuplicateRegistrationError>(),
    )?;
    module.add(
        "SwitchyardModelNotFoundError",
        py.get_type::<SwitchyardModelNotFoundError>(),
    )?;
    module.add(
        "SwitchyardUnsupportedRequestTypeError",
        py.get_type::<SwitchyardUnsupportedRequestTypeError>(),
    )?;
    module.add(
        "SwitchyardProcessorError",
        py.get_type::<SwitchyardProcessorError>(),
    )?;
    module.add(
        "SwitchyardBackendError",
        py.get_type::<SwitchyardBackendError>(),
    )?;
    module.add(
        "SwitchyardUpstreamError",
        py.get_type::<SwitchyardUpstreamError>(),
    )?;
    Ok(())
}
