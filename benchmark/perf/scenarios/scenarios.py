"""Predefined performance test scenarios."""

from benchmark.perf.perf_config import PerfScenario


# Message size approximations (in characters)
MESSAGE_SIZES = {
    "small": 50,    # "Hello, how are you?"
    "medium": 500,  # A paragraph
    "large": 5000,  # Multiple paragraphs / code block
}


# Predefined test scenarios
SCENARIOS = {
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
    """Get list of available scenario names.

    Returns:
        List of scenario identifiers
    """
    return list(SCENARIOS.keys())
