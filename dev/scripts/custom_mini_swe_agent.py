# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Custom MiniSweAgent with env var forwarding fixes for benchmarking.

Usage:
    harbor run \
        --agent mini-swe-agent \
        --agent-import-path scripts.custom_mini_swe_agent:CustomMiniSweAgent \
        ...

Fixes over the upstream MiniSweAgent:
  - Forwards OPENAI_BASE_URL (not just OPENAI_API_BASE) into the container
  - Sets MSWEA_COST_TRACKING=ignore_errors so unlisted models don't crash
"""

import os

from harbor.agents.installed.base import ExecInput
from harbor.agents.installed.mini_swe_agent import MiniSweAgent

# Env vars to forward from the host into the container.
# Maps host var name -> container var name.
_PASSTHROUGH_ENV_VARS = {
    "OPENAI_BASE_URL": "OPENAI_API_BASE",
    "OPENAI_API_BASE": "OPENAI_API_BASE",
    "MSWEA_COST_TRACKING": "MSWEA_COST_TRACKING",
}

# Defaults injected into the container env if not set on the host.
_DEFAULT_ENV = {
    "MSWEA_COST_TRACKING": "ignore_errors",
}


class CustomMiniSweAgent(MiniSweAgent):

    @staticmethod
    def name() -> str:
        return "mini-swe-agent"

    def create_run_agent_commands(self, instruction: str) -> list[ExecInput]:
        exec_inputs = super().create_run_agent_commands(instruction)

        for exec_input in exec_inputs:
            env = exec_input.env or {}

            for host_var, container_var in _PASSTHROUGH_ENV_VARS.items():
                if host_var in os.environ and container_var not in env:
                    env[container_var] = os.environ[host_var]

            for var, default in _DEFAULT_ENV.items():
                if var not in env:
                    env[var] = default

            exec_input.env = env

        return exec_inputs
