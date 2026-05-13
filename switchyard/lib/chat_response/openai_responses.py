# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI Responses API stream adapter re-export."""

from switchyard_rust.core import ChatResponseStream as ResponsesApiStream

__all__ = ["ResponsesApiStream"]
