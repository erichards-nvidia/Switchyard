// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Placeholder binary for the reserved Rust server crate.

use std::process::ExitCode;

fn main() -> ExitCode {
    eprintln!("{}", switchyard_server::status());
    ExitCode::FAILURE
}
