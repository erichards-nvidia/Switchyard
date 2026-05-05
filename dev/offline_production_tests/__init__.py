# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""V2 production end-to-end tests.

Tests in this subpackage exercise the ``SwitchyardV2`` chain end-to-end
through the ``nemo-switchyard`` CLI / ``switchyard_v2_cli`` entry point,
parallel to the V1 integration tests that live one directory up.

Shared fixtures (``get_nvidia_config``, ``find_free_port``,
``wait_for_server``, ``post_with_retry``, ``stop_server_subprocess``,
``rate_limit_between_tests``, etc.) are inherited from the parent
``tests/offline_production_tests/conftest.py`` — pytest walks up the
tree so V2 tests can use them without re-declaring anything.
"""
