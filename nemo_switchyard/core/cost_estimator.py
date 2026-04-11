"""Token cost estimation for LLM models.

Pricing is per 1 million tokens.  Cached-input pricing applies to the
subset of prompt tokens served from the provider's prompt cache.

Usage::

    from nemo_switchyard.core.cost_estimator import estimate_cost, MODEL_PRICING

    stats = requests.get("http://localhost:4000/v1/routing/stats").json()
    breakdown = estimate_cost(stats["models"])
    print(f"Total: ${breakdown['total_cost']:.4f}")
"""

from __future__ import annotations

from typing import Any

MODEL_PRICING: dict[str, dict[str, float]] = {
    "openai/openai/gpt-5.2": {
        "input": 1.75,
        "output": 14.00,
        "cached": 0.175,
    },
    "openai/openai/openai/gpt-5.2": {
        "input": 1.75,
        "output": 14.00,
        "cached": 0.175,
    },
    "nvidia/nvidia/nemotron-3-super-v3": {
        "input": 0.10,
        "output": 0.50,
        "cached": 0.01,
    },
    "openai/nvidia/nvidia/nemotron-3-super-v3": {
        "input": 0.10,
        "output": 0.50,
        "cached": 0.01,
    },
}


def estimate_model_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    pricing: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Estimate cost for a single model's token usage.

    Returns a dict with ``input_cost``, ``output_cost``, and ``total_cost``.
    Unknown models are treated as free (all zeros).
    """
    prices = (pricing or MODEL_PRICING).get(model, {"input": 0, "output": 0, "cached": 0})
    uncached_input = prompt_tokens - cached_tokens
    input_cost = (uncached_input / 1e6) * prices.get("input", 0) + \
                 (cached_tokens / 1e6) * prices.get("cached", 0)
    output_cost = (completion_tokens / 1e6) * prices.get("output", 0)
    return {
        "input_cost": round(input_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(input_cost + output_cost, 6),
    }


def estimate_cost(
    models_stats: dict[str, dict[str, Any]],
    pricing: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Estimate cost from an orchestrator or routing stats ``models`` dict.

    Args:
        models_stats: The ``"models"`` dict from ``GET /v1/routing/stats``.
            Each key is a model ID, each value has ``prompt_tokens``,
            ``completion_tokens``, and optionally ``cached_tokens``.
        pricing: Custom pricing table.  Defaults to :data:`MODEL_PRICING`.

    Returns:
        A dict with per-model breakdowns and a ``total_cost`` key.
    """
    result: dict[str, Any] = {"models": {}, "total_cost": 0.0}
    for model, data in models_stats.items():
        breakdown = estimate_model_cost(
            model=model,
            prompt_tokens=data.get("prompt_tokens", 0),
            completion_tokens=data.get("completion_tokens", 0),
            cached_tokens=data.get("cached_tokens", 0),
            pricing=pricing,
        )
        result["models"][model] = breakdown
        result["total_cost"] += breakdown["total_cost"]
    result["total_cost"] = round(result["total_cost"], 6)
    return result


def format_cost_report(
    stats: dict[str, Any],
    pricing: dict[str, dict[str, float]] | None = None,
) -> str:
    """Format a human-readable cost report from routing stats.

    Args:
        stats: The full response from ``GET /v1/routing/stats``.
        pricing: Custom pricing table.  Defaults to :data:`MODEL_PRICING`.

    Returns:
        Multi-line string suitable for printing.
    """
    models_stats = stats.get("models", {})
    cost = estimate_cost(models_stats, pricing)
    lines: list[str] = []
    lines.append(f"Requests: {stats.get('total_requests', 0)}")
    totals = stats.get("total_tokens", {})
    lines.append(
        f"Tokens:   {totals.get('total', 0):,} "
        f"(prompt: {totals.get('prompt', 0):,}, "
        f"completion: {totals.get('completion', 0):,})"
    )
    lines.append("")
    for model, data in models_stats.items():
        model_cost = cost["models"].get(model, {})
        cached = data.get("cached_tokens", 0)
        uncached = data.get("prompt_tokens", 0) - cached
        tok_total = data.get("total_tokens", 0)
        tok_pct = data.get("token_pct", 0)
        comp_tok = data.get("completion_tokens", 0)
        in_cost = model_cost.get("input_cost", 0)
        out_cost = model_cost.get("output_cost", 0)
        m_total = model_cost.get("total_cost", 0)
        lines.append(f"  {model}:")
        lines.append(f"    Calls:       {data.get('calls', 0)}")
        lines.append(f"    Tokens:      {tok_total:,}  ({tok_pct:.1f}%)")
        lines.append(f"    Input cost:  ${in_cost:,.4f}  "
                      f"({uncached:,} uncached + {cached:,} cached)")
        lines.append(f"    Output cost: ${out_cost:,.4f}  "
                      f"({comp_tok:,} tokens)")
        lines.append(f"    Model total: ${m_total:,.4f}")
        lines.append("")
    lines.append(f"  TOTAL COST: ${cost['total_cost']:,.4f}")
    return "\n".join(lines)
