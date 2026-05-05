# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance test reporting and visualization."""


from dev.benchmarks.perf.perf_config import PerfResult


def generate_performance_report(results: list[PerfResult]) -> str:
    """Generate a comprehensive markdown performance report.

    Args:
        results: List of performance results

    Returns:
        Markdown formatted report
    """
    if not results:
        return "# Performance Test Results\n\nNo results to report.\n"

    lines = [
        "# Performance Test Results",
        "",
        "## Summary",
        "",
    ]

    # Summary table
    lines.extend([
        "| Scenario | Mean (ms) | P95 (ms) | P99 (ms) | Requests/sec |",
        "|----------|-----------|----------|----------|--------------|",
    ])

    for result in results:
        lines.append(
            f"| {result.scenario} | {result.mean_ms:.2f} | {result.p95_ms:.2f} | "
            f"{result.p99_ms:.2f} | {result.throughput_rps:.0f} |"
        )

    lines.append("")

    # Detailed breakdown for each scenario
    lines.extend([
        "## Detailed Results",
        "",
    ])

    for result in results:
        lines.extend(_format_scenario_detail(result))

    # Bottleneck analysis
    lines.extend([
        "## Bottleneck Analysis",
        "",
    ])

    bottlenecks = _identify_bottlenecks(results)
    if bottlenecks:
        for bottleneck in bottlenecks:
            lines.append(f"⚠️ {bottleneck}")
        lines.append("")
    else:
        lines.append("✓ No significant bottlenecks detected")
        lines.append("")

    # Optimization recommendations
    recommendations = _generate_recommendations(results)
    if recommendations:
        lines.extend([
            "## Optimization Recommendations",
            "",
        ])
        for rec in recommendations:
            lines.append(f"- {rec}")
        lines.append("")

    return "\n".join(lines)


def _format_scenario_detail(result: PerfResult) -> list[str]:
    """Format detailed results for a single scenario.

    Args:
        result: Performance result

    Returns:
        List of markdown lines
    """
    lines = [
        f"### {result.scenario}",
        "",
        f"**Iterations:** {result.iterations}",
        "",
        "**Latency Statistics:**",
        f"- Mean: {result.mean_ms:.2f}ms",
        f"- Median: {result.median_ms:.2f}ms",
        f"- P95: {result.p95_ms:.2f}ms",
        f"- P99: {result.p99_ms:.2f}ms",
        f"- Min: {result.min_ms:.2f}ms",
        f"- Max: {result.max_ms:.2f}ms",
        f"- StdDev: {result.stddev_ms:.2f}ms",
        "",
        f"**Throughput:** {result.throughput_rps:.1f} requests/sec",
        "",
    ]

    # Component breakdown
    if result.component_breakdown:
        lines.extend([
            "**Component Breakdown:**",
            "",
        ])

        # Calculate total for percentages
        total_ms = sum(result.component_breakdown.values())

        # Sort by time (descending)
        sorted_components = sorted(
            result.component_breakdown.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        for component, ms in sorted_components:
            percent = (ms / total_ms * 100) if total_ms > 0 else 0
            bar = _create_ascii_bar(percent)
            lines.append(f"{component:20s} {bar} {percent:5.1f}% ({ms:.2f}ms)")

        lines.append("")

    # Request/response sizes
    if result.request_size_bytes > 0 or result.response_size_bytes > 0:
        lines.extend([
            "**Data Sizes:**",
            f"- Request: {_format_bytes(result.request_size_bytes)}",
            f"- Response: {_format_bytes(result.response_size_bytes)}",
            "",
        ])

    return lines


def _create_ascii_bar(percent: float, width: int = 20) -> str:
    """Create an ASCII progress bar.

    Args:
        percent: Percentage (0-100)
        width: Total width of bar in characters

    Returns:
        ASCII bar string
    """
    filled = int(percent / 100 * width)
    empty = width - filled
    return "█" * filled + "░" * empty


def _identify_bottlenecks(results: list[PerfResult]) -> list[str]:
    """Identify performance bottlenecks across scenarios.

    Args:
        results: List of performance results

    Returns:
        List of bottleneck descriptions
    """
    bottlenecks = []

    for result in results:
        if not result.component_breakdown:
            continue

        total_ms = sum(result.component_breakdown.values())
        if total_ms == 0:
            continue

        # Find components that take >30% of total time
        for component, ms in result.component_breakdown.items():
            percent = (ms / total_ms) * 100
            if percent > 30:
                bottlenecks.append(
                    f"**{result.scenario}**: {component} accounts for {percent:.1f}% of overhead ({ms:.2f}ms)"
                )

    return bottlenecks


def _generate_recommendations(results: list[PerfResult]) -> list[str]:
    """Generate optimization recommendations based on results.

    Args:
        results: List of performance results

    Returns:
        List of recommendation strings
    """
    recommendations = []

    # Check for high request buffer overhead
    for result in results:
        buffer_time = result.component_breakdown.get("request_buffer", 0)
        total_time = sum(result.component_breakdown.values())

        if total_time > 0 and buffer_time / total_time > 0.25:
            recommendations.append(
                f"RequestBufferStrategy deepcopy overhead is significant in '{result.scenario}' "
                f"({buffer_time:.2f}ms). Consider shallow copy for read-only fields."
            )

    # Check for scaling issues
    large_scenarios = [r for r in results if "large" in r.scenario.lower()]
    small_scenarios = [r for r in results if "minimal" in r.scenario.lower()]

    if large_scenarios and small_scenarios:
        large = large_scenarios[0]
        small = small_scenarios[0]

        # Check if latency scales super-linearly
        if large.mean_ms / small.mean_ms > 100:  # Rough heuristic
            recommendations.append(
                f"Latency scales poorly from minimal to large scenarios "
                f"({small.mean_ms:.2f}ms → {large.mean_ms:.2f}ms). "
                f"Investigate O(n²) algorithms."
            )

    # Check for high variance
    for result in results:
        cv = (result.stddev_ms / result.mean_ms) if result.mean_ms > 0 else 0
        if cv > 0.3:  # Coefficient of variation > 30%
            recommendations.append(
                f"High variance in '{result.scenario}' scenario (CV={cv:.1%}). "
                f"Results may be unstable or affected by external factors."
            )

    if not recommendations:
        recommendations.append(
            "Performance is within acceptable ranges. No immediate optimizations needed."
        )

    return recommendations


def _format_bytes(size_bytes: int) -> str:
    """Format bytes in human-readable form.

    Args:
        size_bytes: Size in bytes

    Returns:
        Formatted string (e.g., "1.2 KB")
    """
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


def compare_results(
    current: list[PerfResult],
    baseline: list[PerfResult],
) -> str:
    """Compare current results against a baseline.

    Args:
        current: Current performance results
        baseline: Baseline performance results

    Returns:
        Markdown formatted comparison report
    """
    lines = [
        "# Performance Comparison",
        "",
        "| Scenario | Current (ms) | Baseline (ms) | Change | Status |",
        "|----------|--------------|---------------|--------|--------|",
    ]

    # Build lookup for baseline
    baseline_map = {r.scenario: r for r in baseline}

    for result in current:
        baseline_result = baseline_map.get(result.scenario)
        if baseline_result is None:
            lines.append(f"| {result.scenario} | {result.mean_ms:.2f} | N/A | N/A | NEW |")
            continue

        delta_ms = result.mean_ms - baseline_result.mean_ms
        delta_pct = (delta_ms / baseline_result.mean_ms * 100) if baseline_result.mean_ms > 0 else 0

        # Status indicator
        if abs(delta_pct) < 5:
            status = "✓"
        elif delta_pct < 0:
            status = "✓✓"  # Improved
        else:
            status = "⚠️"  # Regressed

        lines.append(
            f"| {result.scenario} | {result.mean_ms:.2f} | {baseline_result.mean_ms:.2f} | "
            f"{delta_pct:+.1f}% | {status} |"
        )

    lines.append("")
    return "\n".join(lines)
