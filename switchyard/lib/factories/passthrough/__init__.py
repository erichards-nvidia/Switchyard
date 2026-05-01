# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Passthrough recipe — single backend with default translator."""
from switchyard.lib.factories.passthrough.factory import (
    PassthroughConfig,
    PassthroughFactory,
)

__all__ = [
    "PassthroughConfig",
    "PassthroughFactory",
]
