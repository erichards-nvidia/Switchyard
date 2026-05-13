# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Anthropic Messages API stream adapter re-export."""

from switchyard_rust.core import ChatResponseStream as AnthropicResponseStream

__all__ = ["AnthropicResponseStream"]
