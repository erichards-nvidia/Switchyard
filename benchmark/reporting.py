"""Benchmark reporting and comparison utilities.

This module provides tools for comparing benchmark results between
primary and baseline endpoints, and generating comprehensive reports.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType

logger = logging.getLogger(__name__)


def load_results_from_directory(
    results_dir: Path,
    benchmark_filter: Optional[BenchmarkType] = None,
) -> list[BenchmarkResult]:
    """Load all benchmark results from a directory.
    
    Args:
        results_dir: Directory containing result JSON files
        benchmark_filter: Optional filter for specific benchmark type
        
    Returns:
        List of BenchmarkResult objects
    """
    results = []
    
    for json_file in results_dir.glob("*.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            
            # Support both old 'via_proxy' and new 'is_baseline' formats
            is_baseline = data.get("is_baseline")
            if is_baseline is None:
                # Legacy format: via_proxy=True means primary (not baseline)
                is_baseline = not data.get("via_proxy", True)
            
            result = BenchmarkResult(
                benchmark=BenchmarkType(data["benchmark"]),
                model=data["model"],
                score=data.get("score"),
                metrics=data.get("metrics", {}),
                is_baseline=is_baseline,
                duration_seconds=data.get("duration_seconds"),
                error=data.get("error"),
            )
            
            if benchmark_filter is None or result.benchmark == benchmark_filter:
                results.append(result)
                
        except Exception as e:
            logger.warning(f"Failed to load {json_file}: {e}")
    
    return results


def compare_primary_baseline(
    primary_result: BenchmarkResult,
    baseline_result: BenchmarkResult,
) -> dict:
    """Compare primary and baseline results for a single benchmark.
    
    Args:
        primary_result: Result from running against the primary endpoint
        baseline_result: Result from baseline API access
        
    Returns:
        Detailed comparison metrics
    """
    comparison = {
        "benchmark": primary_result.benchmark.value,
        "model": primary_result.model,
        "timestamp": datetime.now().isoformat(),
        
        # Scores
        "primary_score": primary_result.score,
        "baseline_score": baseline_result.score,
        "score_delta": None,
        "score_delta_percent": None,
        "score_preserved": None,
        
        # Timing
        "primary_duration_seconds": primary_result.duration_seconds,
        "baseline_duration_seconds": baseline_result.duration_seconds,
        "latency_overhead_seconds": None,
        "latency_overhead_percent": None,
        
        # Status
        "primary_success": primary_result.success,
        "baseline_success": baseline_result.success,
        "both_success": primary_result.success and baseline_result.success,
        
        # Detailed metrics
        "primary_metrics": primary_result.metrics,
        "baseline_metrics": baseline_result.metrics,
    }
    
    # Calculate score comparison
    if primary_result.score is not None and baseline_result.score is not None:
        comparison["score_delta"] = primary_result.score - baseline_result.score
        
        if baseline_result.score != 0:
            delta_pct = (primary_result.score - baseline_result.score) / baseline_result.score * 100
            comparison["score_delta_percent"] = delta_pct
            
            # Score is "preserved" if within 1% of baseline
            comparison["score_preserved"] = abs(delta_pct) < 1.0
    
    # Calculate latency overhead
    if primary_result.duration_seconds and baseline_result.duration_seconds:
        overhead = primary_result.duration_seconds - baseline_result.duration_seconds
        comparison["latency_overhead_seconds"] = overhead
        
        if baseline_result.duration_seconds > 0:
            comparison["latency_overhead_percent"] = (
                overhead / baseline_result.duration_seconds * 100
            )
    
    return comparison


def generate_summary_report(
    results: list[BenchmarkResult],
    comparisons: Optional[list[dict]] = None,
    config: Optional[BenchmarkConfig] = None,
) -> str:
    """Generate a comprehensive markdown summary report.
    
    Args:
        results: List of all benchmark results
        comparisons: List of primary vs baseline comparisons
        config: Benchmark configuration used
        
    Returns:
        Markdown formatted report
    """
    lines = [
        "# Benchmark Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    
    # Configuration section
    if config:
        lines.extend([
            "## Configuration",
            "",
            f"- **Endpoint URL:** {config.endpoint_url}",
            f"- **Model:** {config.model}",
            f"- **Baseline Comparison:** {'Enabled' if config.run_baseline else 'Disabled'}",
            "",
        ])
    
    # Executive summary
    primary_results = [r for r in results if not r.is_baseline]
    baseline_results = [r for r in results if r.is_baseline]
    
    primary_success = sum(1 for r in primary_results if r.success)
    primary_total = len(primary_results)
    success_rate_line = (
        f"- **Primary Success Rate:** {primary_success}/{primary_total} "
        f"({primary_success / primary_total * 100:.1f}%)"
        if primary_total > 0
        else "- **Primary Success Rate:** 0/0 (N/A)"
    )
    
    lines.extend([
        "## Executive Summary",
        "",
        f"- **Benchmarks Run:** {len(set(r.benchmark for r in results))}",
        success_rate_line,
    ])
    
    if comparisons:
        preserved = sum(1 for c in comparisons if c.get("score_preserved", False))
        lines.append(
            f"- **Score Preserved:** {preserved}/{len(comparisons)} benchmarks"
        )
    
    lines.append("")
    
    # Detailed results table
    lines.extend([
        "## Benchmark Results",
        "",
        "| Benchmark | Mode | Model | Score | Duration | Status |",
        "|-----------|------|-------|-------|----------|--------|",
    ])
    
    for result in sorted(results, key=lambda r: (r.benchmark.value, r.is_baseline)):
        mode = "Baseline" if result.is_baseline else "Primary"
        score_str = f"{result.score:.2%}" if result.score is not None else "N/A"
        duration_str = (
            f"{result.duration_seconds:.1f}s"
            if result.duration_seconds is not None
            else "N/A"
        )
        status = "Pass" if result.success else f"Fail"
        
        lines.append(
            f"| {result.benchmark.value} | {mode} | {result.model} | "
            f"{score_str} | {duration_str} | {status} |"
        )
    
    lines.append("")
    
    # Comparison section
    if comparisons:
        lines.extend([
            "## Primary vs Baseline Comparison",
            "",
            "| Benchmark | Primary | Baseline | Delta | Overhead | Preserved |",
            "|-----------|---------|----------|-------|----------|-----------|",
        ])
        
        for comp in comparisons:
            primary_score = (
                f"{comp['primary_score']:.2%}"
                if comp.get("primary_score") is not None
                else "N/A"
            )
            baseline_score = (
                f"{comp['baseline_score']:.2%}"
                if comp.get("baseline_score") is not None
                else "N/A"
            )
            
            delta_str = "N/A"
            if comp.get('score_delta_percent') is not None:
                delta_str = f"{comp['score_delta_percent']:+.2f}%"
            
            overhead_str = "N/A"
            if comp.get('latency_overhead_percent') is not None:
                overhead_str = f"{comp['latency_overhead_percent']:+.1f}%"
            
            preserved = "N/A"
            if comp.get("both_success"):
                if comp.get("score_preserved") is True:
                    preserved = "Yes"
                elif comp.get("score_preserved") is False:
                    preserved = "No"
            
            lines.append(
                f"| {comp['benchmark']} | {primary_score} | {baseline_score} | "
                f"{delta_str} | {overhead_str} | {preserved} |"
            )
        
        lines.append("")
        
        # Analysis
        lines.extend([
            "### Analysis",
            "",
        ])
        
        # Score preservation
        preserved_count = sum(1 for c in comparisons if c.get('score_preserved'))
        if preserved_count == len(comparisons):
            lines.append(
                "**Score Fidelity:** All benchmarks show scores preserved within 1% of baseline. "
                "The endpoint is not degrading model performance."
            )
        elif preserved_count > 0:
            degraded = [
                c["benchmark"]
                for c in comparisons
                if c.get("score_preserved") is False
            ]
            lines.append(
                f"**Score Fidelity:** {preserved_count}/{len(comparisons)} benchmarks preserved. "
                f"Degradation observed in: {', '.join(degraded)}"
            )
        
        lines.append("")
        
        # Latency overhead
        overheads = [c['latency_overhead_percent'] for c in comparisons 
                    if c.get('latency_overhead_percent') is not None]
        if overheads:
            avg_overhead = sum(overheads) / len(overheads)
            lines.append(
                f"**Latency Overhead:** Average {avg_overhead:+.1f}% across all benchmarks."
            )
        
        lines.append("")
    
    # Errors section
    failed = [r for r in results if not r.success]
    if failed:
        lines.extend([
            "## Errors",
            "",
        ])
        
        for result in failed:
            mode = "baseline" if result.is_baseline else "primary"
            lines.extend([
                f"### {result.benchmark.value} ({mode})",
                "",
                f"```",
                f"{result.error}",
                f"```",
                "",
            ])
    
    # Recommendations
    lines.extend([
        "## Recommendations",
        "",
    ])
    
    recommendations = []
    
    if comparisons:
        degraded = [
            c
            for c in comparisons
            if c.get("score_preserved") is False and c.get("both_success")
        ]
        if degraded:
            recommendations.append(
                "- Investigate score degradation in: " + 
                ", ".join(c['benchmark'] for c in degraded)
            )
        
        high_overhead = [c for c in comparisons 
                        if c.get('latency_overhead_percent', 0) > 10]
        if high_overhead:
            recommendations.append(
                "- Consider optimizing endpoint latency for: " +
                ", ".join(c['benchmark'] for c in high_overhead)
            )
    
    if failed:
        recommendations.append(
            f"- Fix {len(failed)} failing benchmark(s) before production use"
        )
    
    if not recommendations:
        recommendations.append("- All benchmarks passing with acceptable performance")
    
    lines.extend(recommendations)
    lines.append("")
    
    return "\n".join(lines)


def generate_json_report(
    results: list[BenchmarkResult],
    comparisons: Optional[list[dict]] = None,
    config: Optional[BenchmarkConfig] = None,
) -> dict:
    """Generate a JSON formatted report.
    
    Args:
        results: List of all benchmark results
        comparisons: List of primary vs baseline comparisons
        config: Benchmark configuration used
        
    Returns:
        Dict suitable for JSON serialization
    """
    return {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "endpoint_url": config.endpoint_url if config else None,
            "model": config.model if config else None,
            "run_baseline": config.run_baseline if config else None,
        },
        "results": [r.to_dict() for r in results],
        "comparisons": comparisons or [],
        "summary": {
            "total_benchmarks": len(set(r.benchmark for r in results)),
            "primary_results": len([r for r in results if not r.is_baseline]),
            "baseline_results": len([r for r in results if r.is_baseline]),
            "success_rate": sum(1 for r in results if r.success) / len(results) if results else 0,
        },
    }


def save_report(
    report: str,
    output_path: Path,
    format: str = "markdown",
) -> None:
    """Save a report to file.
    
    Args:
        report: Report content (string or dict for JSON)
        output_path: Path to save the report
        format: 'markdown' or 'json'
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == "json" and isinstance(report, dict):
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
    else:
        with open(output_path, "w") as f:
            f.write(report if isinstance(report, str) else str(report))
    
    logger.info(f"Report saved to {output_path}")
