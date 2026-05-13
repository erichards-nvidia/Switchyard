# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI Chat Completions stream adapter re-export."""

from switchyard_rust.core import ChatResponseStream as ResponseStream

__all__ = ["ResponseStream"]
