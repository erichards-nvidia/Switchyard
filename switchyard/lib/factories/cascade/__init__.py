# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cascade routing — signal-driven tier picker over :class:`MultiLlmBackend`.

Importing this module registers :class:`CascadeFactory` under ``"cascade"``.
"""

from switchyard.lib.factories.cascade.config import (
    CascadeConfig,
    CascadePickerMode,
    ClassifierConfig,
)
from switchyard.lib.factories.cascade.factory import CascadeFactory

__all__ = [
    "CascadeConfig",
    "CascadeFactory",
    "CascadePickerMode",
    "ClassifierConfig",
]
