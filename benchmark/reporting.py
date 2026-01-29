"""Benchmark reporting and comparison utilities.

This module provides tools for comparing benchmark results between
proxy and baseline runs, and generating comprehensive reports.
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
            
            result = BenchmarkResult(
                benchmark=BenchmarkType(data["benchmark"]),
                model=data["model"],
                score=data.get("score"),
                metrics=data.get("metrics", {}),
                via_proxy=data.get("via_proxy", True),
                duration_seconds=data.get("duration_seconds"),
                error=data.get("error"),
            )
            
            if benchmark_filter is None or result.benchmark == benchmark_filter:
                results.append(result)
                
        except Exception as e:
            logger.warning(f"Failed to load {json_file}: {e}")
    
    return results


def compare_proxy_baseline(
    proxy_result: BenchmarkResult,
    baseline_result: BenchmarkResult,
) -> dict:
    """Compare proxy and baseline results for a single benchmark.
    
    Args:
        proxy_result: Result from running through the proxy
        baseline_result: Result from direct API access
        
    Returns:
        Detailed comparison metrics
    """
    comparison = {
        "benchmark": proxy_result.benchmark.value,
        "model": proxy_result.model,
        "timestamp": datetime.now().isoformat(),
        
        # Scores
        "proxy_score": proxy_result.score,
        "baseline_score": baseline_result.score,
        "score_delta": None,
        "score_delta_percent": None,
        "score_preserved": None,
        
        # Timing
        "proxy_duration_seconds": proxy_result.duration_seconds,
        "baseline_duration_seconds": baseline_result.duration_seconds,
        "latency_overhead_seconds": None,
        "latency_overhead_percent": None,
        
        # Status
        "proxy_success": proxy_result.success,
        "baseline_success": baseline_result.success,
        "both_success": proxy_result.success and baseline_result.success,
        
        # Detailed metrics
        "proxy_metrics": proxy_result.metrics,
        "baseline_metrics": baseline_result.metrics,
    }
    
    # Calculate score comparison
    if proxy_result.score is not None and baseline_result.score is not None:
        comparison["score_delta"] = proxy_result.score - baseline_result.score
        
        if baseline_result.score != 0:
            delta_pct = (proxy_result.score - baseline_result.score) / baseline_result.score * 100
            comparison["score_delta_percent"] = delta_pct
            
            # Score is "preserved" if within 1% of baseline
            comparison["score_preserved"] = abs(delta_pct) < 1.0
    
    # Calculate latency overhead
    if proxy_result.duration_seconds and baseline_result.duration_seconds:
        overhead = proxy_result.duration_seconds - baseline_result.duration_seconds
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
        comparisons: List of proxy vs baseline comparisons
        config: Benchmark configuration used
        
    Returns:
        Markdown formatted report
    """
    lines = [
        "# Adaptive Inference Proxy - Benchmark Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    
    # Configuration section
    if config:
        lines.extend([
            "## Configuration",
            "",
            f"- **Proxy URL:** {config.proxy_url}",
            f"- **Model:** {config.model}",
            f"- **Baseline Comparison:** {'Enabled' if config.run_baseline else 'Disabled'}",
            "",
        ])
    
    # Executive summary
    proxy_results = [r for r in results if r.via_proxy]
    baseline_results = [r for r in results if not r.via_proxy]
    
    proxy_success = sum(1 for r in proxy_results if r.success)
    proxy_total = len(proxy_results)
    success_rate_line = (
        f"- **Proxy Success Rate:** {proxy_success}/{proxy_total} "
        f"({proxy_success / proxy_total * 100:.1f}%)"
        if proxy_total > 0
        else "- **Proxy Success Rate:** 0/0 (N/A)"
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
    
    for result in sorted(results, key=lambda r: (r.benchmark.value, not r.via_proxy)):
        mode = "Proxy" if result.via_proxy else "Baseline"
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
            "## Proxy vs Baseline Comparison",
            "",
            "| Benchmark | Proxy | Baseline | Delta | Overhead | Preserved |",
            "|-----------|-------|----------|-------|----------|-----------|",
        ])
        
        for comp in comparisons:
            proxy_score = (
                f"{comp['proxy_score']:.2%}"
                if comp.get("proxy_score") is not None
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
                f"| {comp['benchmark']} | {proxy_score} | {baseline_score} | "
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
                "The proxy is not degrading model performance."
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
            mode = "proxy" if result.via_proxy else "baseline"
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
                "- Consider optimizing proxy latency for: " +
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
        comparisons: List of proxy vs baseline comparisons
        config: Benchmark configuration used
        
    Returns:
        Dict suitable for JSON serialization
    """
    return {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "proxy_url": config.proxy_url if config else None,
            "model": config.model if config else None,
            "run_baseline": config.run_baseline if config else None,
        },
        "results": [r.to_dict() for r in results],
        "comparisons": comparisons or [],
        "summary": {
            "total_benchmarks": len(set(r.benchmark for r in results)),
            "proxy_results": len([r for r in results if r.via_proxy]),
            "baseline_results": len([r for r in results if not r.via_proxy]),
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
