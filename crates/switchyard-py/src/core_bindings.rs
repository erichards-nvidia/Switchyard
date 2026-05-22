// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PyO3 bindings for `switchyard-core`.

use pyo3::prelude::*;

pub(crate) mod context;
pub(crate) mod executor;
pub(crate) mod pipeline;
pub(crate) mod request;
pub(crate) mod response;
pub(crate) mod roles;
pub(crate) mod switchyard;
pub(crate) mod table;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    context::register(module)?;
    request::register(module)?;
    response::register(module)?;
    roles::register(module)?;
    pipeline::register(module)?;
    switchyard::register(module)?;
    table::register(module)?;
    Ok(())
}
