# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Predefined performance test scenarios for the V2 profiling harness.

Scenarios fall into two groups:

- **Format-uniform scenarios** (inherited from the original suite) use
  OpenAI Chat Completions on both the inbound and backend sides.  They
  measure pure library overhead (request/response object handling,
  mock backend synthesis, response translation) without exercising the
  cross-format translation engine.
- **Cross-format scenarios** (new in V2) pair a non-matching inbound
  wire format with a constrained backend, forcing
  :meth:`ChatRequestTranslationEngine.to_any_of` to run on the hot
  path.  These capture the V2-specific cost that V1's deepcopy-heavy
  buffer strategy did not.
"""

from dev.benchmarks.perf.perf_config import PerfScenario

MESSAGE_SIZES = {
    "small": 50,
    "medium": 500,
    "large": 5000,
}

SCENARIOS = {
    # ---- format-uniform: OpenAI Chat on both ends -------------------
    "minimal": PerfScenario(
        name="minimal",
        message_count=1,
        message_size="small",
        tools_count=0,
        tool_calls_count=0,
        streaming=False,
        iterations=100,
        warmup_iterations=10,
    ),
    "standard": PerfScenario(
        name="standard",
        message_count=10,
        message_size="medium",
        tools_count=5,
        tool_calls_count=2,
        streaming=False,
        iterations=50,
        warmup_iterations=10,
    ),
    "large_history": PerfScenario(
        name="large_history",
        message_count=50,
        message_size="large",
        tools_count=10,
        tool_calls_count=5,
        streaming=False,
        iterations=20,
        warmup_iterations=5,
    ),
    "streaming_small": PerfScenario(
        name="streaming_small",
        message_count=5,
        message_size="small",
        tools_count=0,
        tool_calls_count=0,
        streaming=True,
        iterations=50,
        warmup_iterations=10,
    ),
    "streaming_large": PerfScenario(
        name="streaming_large",
        message_count=20,
        message_size="large",
        tools_count=10,
        tool_calls_count=3,
        streaming=True,
        iterations=20,
        warmup_iterations=5,
    ),
    "tools_heavy": PerfScenario(
        name="tools_heavy",
        message_count=10,
        message_size="medium",
        tools_count=20,
        tool_calls_count=8,
        streaming=False,
        iterations=30,
        warmup_iterations=5,
    ),

    # ---- cross-format: exercise ChatRequestTranslationEngine ---------
    # Anthropic inbound -> backend that only speaks OpenAI Chat.  The
    # backend's first line (``to_any_of``) must translate, so these
    # scenarios surface the V2-specific translation cost.
    "anthropic_in_openai_out": PerfScenario(
        name="anthropic_in_openai_out",
        message_count=10,
        message_size="medium",
        tools_count=5,
        tool_calls_count=2,
        streaming=False,
        iterations=50,
        warmup_iterations=10,
        request_format="anthropic",
        backend_format="mock_openai_chat",
    ),
    # OpenAI Chat inbound -> backend that only speaks Anthropic.  The
    # symmetrical direction; stresses the other half of the translator.
    "openai_in_anthropic_out": PerfScenario(
        name="openai_in_anthropic_out",
        message_count=10,
        message_size="medium",
        tools_count=5,
        tool_calls_count=2,
        streaming=False,
        iterations=50,
        warmup_iterations=10,
        request_format="openai_chat",
        backend_format="mock_anthropic",
    ),
    # Responses API inbound -> OpenAI Chat backend.  Exercises the
    # Responses -> Chat conversion path (the most common translator
    # path in production when using a Responses-API client against a
    # Chat-Completions-only backend).
    "responses_in_openai_out": PerfScenario(
        name="responses_in_openai_out",
        message_count=10,
        message_size="medium",
        tools_count=5,
        tool_calls_count=2,
        streaming=False,
        iterations=50,
        warmup_iterations=10,
        request_format="responses",
        backend_format="mock_openai_chat",
    ),
}


def get_scenario(name: str) -> PerfScenario:
    """Get a scenario by name.

    Args:
        name: Scenario identifier

    Returns:
        PerfScenario instance

    Raises:
        KeyError: If scenario name not found
    """
    if name not in SCENARIOS:
        available = ", ".join(SCENARIOS.keys())
        raise KeyError(f"Unknown scenario '{name}'. Available: {available}")
    return SCENARIOS[name]


def list_scenarios() -> list[str]:
    """Get list of available scenario names."""
    return list(SCENARIOS.keys())
