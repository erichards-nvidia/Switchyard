"""Per-model + per-tier token statistics for :class:`RandomRoutingLLMBackend`.

Hybrid wire shape designed fresh for V2 — no legacy V1 RouteLLM
constraints.  The primary store is a ``models`` dict keyed by model
name (so ``cost_estimator.estimate_cost(stats["models"])`` works
without an adapter), with a compact ``tiers`` summary on top that
names which model plays the strong / weak role for random routing.

``cache_creation_tokens`` is a first-class subset of ``prompt_tokens``
so that Anthropic's 1.25× cache-write premium is visible at the stats
layer (V1's stats silently folded it into the base input bucket,
undercounting cost by ~25 % on cache-heavy traffic).  It is always 0
for OpenAI-shaped responses.

The wire shape returned by :meth:`RoutingStats.to_dict`::

    {
        "total_requests": int,
        "total_tokens": {
            "prompt": int, "completion": int, "total": int,
            "reasoning": int,                # subset of completion
            "cached": int,                   # subset of prompt (cache reads)
            "cache_creation": int,           # subset of prompt (cache writes)
        },
        "models": {
            "<model-name>": {
                "tier": "strong" | "weak",
                "calls": int,
                "prompt_tokens": int,
                "completion_tokens": int,
                "total_tokens": int,
                "reasoning_tokens": int,
                "cached_tokens": int,
                "cache_creation_tokens": int,
                "token_pct": float,          # share of total tokens
            },
            ...
        },
        "tiers": {
            "strong": {"model": "...", "calls": int,
                        "request_pct": float, "total_tokens": int,
                        "token_pct": float},
            "weak":   {...},
        },
    }

Subset invariant: ``cached_tokens + cache_creation_tokens <=
prompt_tokens``.  Violations are warned (not raised) so a flaky
upstream usage block can't crash the server.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


@dataclass
class ModelTokenStats:
    """Accumulated token usage for a single model across all requests.

    Field semantics, preserved across formats:

    * ``prompt_tokens`` — total input billed.  For OpenAI this is the
      SDK's ``prompt_tokens``; for Anthropic it is the sum
      ``input_tokens + cache_creation_input_tokens +
      cache_read_input_tokens`` because Anthropic's ``input_tokens``
      excludes the two cache buckets (they are sibling fields, not
      parent/child).  Normalising here means downstream cost math is
      uniform across backends.
    * ``completion_tokens`` — total output tokens.  OpenAI
      ``completion_tokens`` / Responses ``output_tokens`` / Anthropic
      ``output_tokens``.
    * ``total_tokens`` — ``prompt_tokens + completion_tokens``.
    * ``reasoning_tokens`` — subset of ``completion_tokens`` spent on
      thinking / chain-of-thought.  Reported by OpenAI (Chat +
      Responses) when the provider fills
      ``completion_tokens_details.reasoning_tokens`` /
      ``output_tokens_details.reasoning_tokens``.  Anthropic does not
      expose a thinking-token count on the Messages API so this stays
      at 0 for Anthropic tiers.
    * ``cached_tokens`` — subset of ``prompt_tokens`` served from the
      provider's prompt cache (cache *read* / hit).  Priced at 0.1× on
      Anthropic.
    * ``cache_creation_tokens`` — subset of ``prompt_tokens`` written
      to the provider's prompt cache (cache *write*, 5-minute TTL by
      default).  Priced at 1.25× on Anthropic.  Always 0 on OpenAI —
      OpenAI's caching has no write premium and no explicit creation
      counter.
    """

    tier: str                       # "strong" | "weak"
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0       # subset of completion_tokens
    cached_tokens: int = 0          # subset of prompt_tokens (cache reads)
    cache_creation_tokens: int = 0  # subset of prompt_tokens (cache writes)

    def record_usage(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int = 0,
        cached_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> None:
        """Accumulate one response's usage into this model's bucket.

        ``total_tokens`` is recomputed from prompt + completion so that
        a backend that returns only the two grand totals (no
        ``total_tokens`` field on ``usage``) still lands the right
        sum.  The caller may pass ``completion_tokens=0`` on a
        request that errored after the headers but before any content
        — we still bump ``calls`` via :meth:`record_call`, never here.

        Subset invariant (``cached + cache_creation <=
        prompt_tokens``) is logged as a warning when violated.  Silent
        fix: the stats are still recorded verbatim — consumers see
        what the provider actually said, even if it's inconsistent.
        """
        if cached_tokens + cache_creation_tokens > prompt_tokens:
            log.warning(
                "cached(%d) + cache_creation(%d) > prompt(%d) for tier=%s; "
                "provider returned inconsistent usage, recording anyway",
                cached_tokens,
                cache_creation_tokens,
                prompt_tokens,
                self.tier,
            )
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += prompt_tokens + completion_tokens
        self.reasoning_tokens += reasoning_tokens
        self.cached_tokens += cached_tokens
        self.cache_creation_tokens += cache_creation_tokens

    def record_call(self) -> None:
        """Bump the per-model request counter.

        Separate from :meth:`record_usage` so we count attempts, not
        just successful completions — an upstream error still counts
        as a routed request.
        """
        self.calls += 1


@dataclass
class RoutingStats:
    """Aggregated token + request stats for random routing.

    The ``models`` dict is the authoritative store — per-tier
    aggregates emitted from :meth:`to_dict` are computed on read by
    summing model entries whose ``tier`` matches.  That keeps the two
    views consistent by construction (no chance of the strong/weak
    tiers drifting from the per-model numbers).

    :attr:`strong_model` and :attr:`weak_model` are captured at
    construction time so that :meth:`to_dict` can emit a valid
    ``tiers`` summary even before any request has landed.
    """

    strong_model: str
    weak_model: str
    models: dict[str, ModelTokenStats] = field(default_factory=dict)
    total_requests: int = 0

    def ensure_model(self, model: str, tier: str) -> ModelTokenStats:
        """Return the per-model bucket, creating it on first touch.

        Using this helper on every record path means callers never
        have to open-code the dict-get pattern and the ``tier`` label
        stays consistent with the routing config.
        """
        existing = self.models.get(model)
        if existing is None:
            bucket = ModelTokenStats(tier=tier)
            self.models[model] = bucket
            return bucket
        return existing

    def record_decision(self, model: str, tier: str) -> None:
        """Record that a request was routed to *model* (tier attribution).

        Called **before** the upstream LLM call so that
        ``total_requests`` reflects routing decisions, not just
        successful completions.
        """
        self.ensure_model(model, tier).record_call()
        self.total_requests += 1

    def record_usage(
        self,
        model: str,
        tier: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int = 0,
        cached_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> None:
        """Record token usage on a model bucket (after successful call)."""
        self.ensure_model(model, tier).record_usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )

    # -- Aggregate views ---------------------------------------------------

    def _sum(self, field_name: str) -> int:
        return sum(getattr(b, field_name) for b in self.models.values())

    def _tier_sum(self, tier: str, field_name: str) -> int:
        return sum(
            getattr(b, field_name)
            for b in self.models.values()
            if b.tier == tier
        )

    def _tier_calls(self, tier: str) -> int:
        return self._tier_sum(tier, "calls")

    def _pct(self, part: float, whole: float) -> float:
        return (part / whole * 100) if whole else 0.0

    # -- Serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, object]:
        """Snapshot as the hybrid JSON shape documented in the module docstring.

        Return type is ``dict[str, object]`` rather than
        ``dict[str, Any]`` because the dict is heterogeneous
        (str / int / float / nested dicts) and the project bans
        explicit ``Any`` — ``object`` keeps the shape open to
        JSON-serialisable values while still type-checking.
        """
        total_prompt = self._sum("prompt_tokens")
        total_completion = self._sum("completion_tokens")
        total_tokens = total_prompt + total_completion

        models_out: dict[str, dict[str, object]] = {}
        for name, bucket in self.models.items():
            models_out[name] = {
                "tier": bucket.tier,
                "calls": bucket.calls,
                "prompt_tokens": bucket.prompt_tokens,
                "completion_tokens": bucket.completion_tokens,
                "total_tokens": bucket.total_tokens,
                "reasoning_tokens": bucket.reasoning_tokens,
                "cached_tokens": bucket.cached_tokens,
                "cache_creation_tokens": bucket.cache_creation_tokens,
                "token_pct": round(
                    self._pct(bucket.total_tokens, total_tokens), 2,
                ),
            }

        def _tier_summary(tier: str, model: str) -> dict[str, object]:
            calls = self._tier_calls(tier)
            toks = self._tier_sum(tier, "total_tokens")
            return {
                "model": model,
                "calls": calls,
                "request_pct": round(self._pct(calls, self.total_requests), 2),
                "total_tokens": toks,
                "token_pct": round(self._pct(toks, total_tokens), 2),
            }

        return {
            "total_requests": self.total_requests,
            "total_tokens": {
                "prompt": total_prompt,
                "completion": total_completion,
                "total": total_tokens,
                "reasoning": self._sum("reasoning_tokens"),
                "cached": self._sum("cached_tokens"),
                "cache_creation": self._sum("cache_creation_tokens"),
            },
            "models": models_out,
            "tiers": {
                "strong": _tier_summary("strong", self.strong_model),
                "weak": _tier_summary("weak", self.weak_model),
            },
        }
