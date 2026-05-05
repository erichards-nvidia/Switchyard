# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP serving primitives shared by V1 and V2 switchyards.

Exposes:

* ``server_util`` — CLI helpers used by both V1 and V2 switchyards.
* ``switchyard_v2_app`` — FastAPI app factory for a ``SwitchyardV2`` chain.
"""

from switchyard.server.server_util import (
    DEFAULT_SECRETS_FILE,
    REPO_ROOT,
    add_common_args,
    add_rl_logging_args,
    add_transport_args,
    build_and_serve,
    ensure_openai_api_key_env,
    load_secrets,
    resolve_config_with_secrets,
    resolve_credentials_from_env,
)

__all__ = [
    "DEFAULT_SECRETS_FILE",
    "REPO_ROOT",
    "add_common_args",
    "add_rl_logging_args",
    "add_transport_args",
    "build_and_serve",
    "ensure_openai_api_key_env",
    "load_secrets",
    "resolve_config_with_secrets",
    "resolve_credentials_from_env",
]
