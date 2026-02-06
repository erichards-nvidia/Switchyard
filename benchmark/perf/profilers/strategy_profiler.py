"""Instrumented strategy wrapper for performance profiling."""

import time
from typing import Any

from nemo_switchyard.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy


class InstrumentedStrategy(NemoSwitchyardStrategy):
    """Wrapper that times strategy execution without modifying behavior.

    This wrapper measures the execution time of both sync and async strategy
    methods, storing timings for later analysis. The wrapper is transparent
    to the strategy chain - it doesn't modify data or context beyond timing.

    Attributes:
        strategy: The wrapped strategy instance
        name: Name for identifying this strategy in results
        timings: List of execution times in milliseconds
    """

    def __init__(self, strategy: NemoSwitchyardStrategy, name: str):
        """Initialize instrumented wrapper.

        Args:
            strategy: Strategy to wrap
            name: Identifier for this strategy in results
        """
        self.strategy = strategy
        self.name = name
        self.timings: list[float] = []

    def process(self, ctx: ProxyContext, data: Any) -> Any:
        """Execute strategy and measure sync execution time.

        Args:
            ctx: Proxy context
            data: Input data from previous strategy

        Returns:
            Output from wrapped strategy
        """
        start = time.perf_counter()
        result = self.strategy.process(ctx, data)
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.timings.append(elapsed_ms)
        return result

    async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
        """Execute strategy and measure async execution time.

        Args:
            ctx: Proxy context
            data: Input data from previous strategy

        Returns:
            Output from wrapped strategy
        """
        start = time.perf_counter()
        result = await self.strategy.aprocess(ctx, data)
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.timings.append(elapsed_ms)
        return result

    def reset_timings(self) -> None:
        """Clear accumulated timing data."""
        self.timings.clear()

    def get_latest_timing(self) -> float:
        """Get the most recent timing measurement.

        Returns:
            Latest timing in milliseconds, or 0.0 if no timings recorded
        """
        return self.timings[-1] if self.timings else 0.0

    def get_average_timing(self) -> float:
        """Calculate average timing across all measurements.

        Returns:
            Average timing in milliseconds, or 0.0 if no timings recorded
        """
        if not self.timings:
            return 0.0
        return sum(self.timings) / len(self.timings)
