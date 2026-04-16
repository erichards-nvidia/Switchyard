"""Stats tracking for the LangGraph orchestrator strategy.

Wire-compatible with the Agents SDK ``OrchestratorStats`` so the
``/v1/routing/stats`` endpoint works unchanged.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _ModelStats:
    """Accumulated token stats for a single model."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class LangGraphOrchestratorStats:
    """Per-model token and request stats for the LangGraph orchestrator."""

    models: dict[str, _ModelStats] = field(default_factory=dict)
    total_requests: int = 0

    def record_request(self) -> None:
        self.total_requests += 1

    def record_usage(
        self, model: str, prompt: int, completion: int,
        reasoning: int = 0, cached: int = 0,
    ) -> None:
        if model not in self.models:
            self.models[model] = _ModelStats()
        bucket = self.models[model]
        bucket.calls += 1
        bucket.prompt_tokens += prompt
        bucket.completion_tokens += completion
        bucket.total_tokens += prompt + completion
        bucket.reasoning_tokens += reasoning
        bucket.cached_tokens += cached

    def to_dict(self) -> dict[str, Any]:
        total_prompt = sum(m.prompt_tokens for m in self.models.values())
        total_completion = sum(m.completion_tokens for m in self.models.values())
        total_tokens = total_prompt + total_completion
        result: dict[str, Any] = {
            "total_requests": self.total_requests,
            "total_tokens": {
                "prompt": total_prompt,
                "completion": total_completion,
                "total": total_tokens,
            },
            "models": {},
        }
        for model, stats in self.models.items():
            pct = (stats.total_tokens / total_tokens * 100) if total_tokens else 0.0
            result["models"][model] = {
                "calls": stats.calls,
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.total_tokens,
                "token_pct": round(pct, 2),
                "reasoning_tokens": stats.reasoning_tokens,
                "cached_tokens": stats.cached_tokens,
            }
        return result

    def reset(self) -> None:
        self.models.clear()
        self.total_requests = 0


class StatsCallbackHandler:
    """Records per-model token usage from LangChain callback events."""

    def __init__(
        self,
        stats: LangGraphOrchestratorStats,
        lock: threading.Lock,
    ) -> None:
        self._stats = stats
        self._lock = lock

    def record(self, model: str, usage: dict[str, int]) -> None:
        prompt = usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0) or 0
        completion = (
            usage.get("completion_tokens", 0)
            or usage.get("output_tokens", 0)
            or 0
        )
        with self._lock:
            self._stats.record_usage(model, prompt, completion)
