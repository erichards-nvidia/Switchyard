#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scan a trace directory and report strong vs. weak token/request breakdown.

Usage:
    python scripts/trace_breakdown.py ./my_traces
    python scripts/trace_breakdown.py ./logs/claude_code_traces --by-model
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Rough chars-per-token ratio.  ~4 chars/tok is a widely used approximation
# for English text with code mixed in.  Good enough for cost comparisons.
CHARS_PER_TOKEN = 4


@dataclass
class Bucket:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    models: dict[str, int] = field(default_factory=dict)
    latencies_ms: list[float] = field(default_factory=list)

    def add(
        self,
        prompt: int,
        completion: int,
        total: int,
        model: str,
        latency_ms: float | None = None,
    ) -> None:
        self.requests += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total
        self.models[model] = self.models.get(model, 0) + 1
        if latency_ms is not None and latency_ms > 0:
            self.latencies_ms.append(latency_ms)


# ------------------------------------------------------------------
# Token extraction / estimation
# ------------------------------------------------------------------

def _content_chars(msg: dict) -> int:
    """Character count of a message's content (handles str and list-of-blocks)."""
    c = msg.get("content")
    if c is None:
        return 0
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):
        return len(json.dumps(c))
    return len(str(c))


def _estimate_tokens_from_messages(trace: dict) -> tuple[int, int, int]:
    """Estimate prompt/completion tokens from message content + tools.

    Prompt = all messages except the final assistant + tool definitions.
    Completion = final assistant message content + tool_calls.
    """
    messages = trace.get("messages") or []
    if not messages:
        # Pair format: request.messages
        req = trace.get("request", {})
        messages = req.get("messages") or []

    if not messages:
        return 0, 0, 0

    # Find the last assistant message → that's the completion
    last_asst_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "assistant":
            last_asst_idx = i
            break

    prompt_chars = 0
    completion_chars = 0

    for i, msg in enumerate(messages):
        chars = _content_chars(msg)
        # Tool calls in assistant messages are part of the output
        tc = msg.get("tool_calls")
        if tc:
            chars += len(json.dumps(tc))
        if i == last_asst_idx:
            completion_chars += chars
        else:
            prompt_chars += chars

    # Add tool definitions to prompt
    tools = trace.get("tools")
    if not tools:
        tools = trace.get("request", {}).get("tools")
    if tools:
        prompt_chars += len(json.dumps(tools))

    prompt_tok = prompt_chars // CHARS_PER_TOKEN
    completion_tok = completion_chars // CHARS_PER_TOKEN
    return prompt_tok, completion_tok, prompt_tok + completion_tok


def _extract_usage(trace: dict) -> tuple[int, int, int, bool]:
    """Pull token counts. Returns (prompt, completion, total, is_estimated)."""
    # Pair format: response.usage
    resp = trace.get("response")
    if isinstance(resp, dict):
        u = resp.get("usage", {})
        if u and (u.get("total_tokens") or u.get("prompt_tokens")):
            return (
                u.get("prompt_tokens", 0) or 0,
                u.get("completion_tokens", 0) or 0,
                u.get("total_tokens", 0) or 0,
                False,
            )

    # Message-history format: top-level usage or token_count
    for key in ("usage", "token_count"):
        u = trace.get(key, {})
        if u and (u.get("total_tokens") or u.get("prompt_tokens")):
            return (
                u.get("prompt_tokens", 0) or 0,
                u.get("completion_tokens", 0) or 0,
                u.get("total_tokens", 0) or 0,
                False,
            )

    # Fall back to estimation from content
    p, c, t = _estimate_tokens_from_messages(trace)
    return p, c, t, True


def _extract_latency(trace: dict) -> float | None:
    """Pull latency from duration_ms field if present."""
    d = trace.get("duration_ms")
    if d and d > 0:
        return float(d)
    # Pair format
    d = trace.get("duration")
    if d and d > 0:
        return float(d)
    return None


# ------------------------------------------------------------------
# Scan
# ------------------------------------------------------------------

def scan(trace_dir: Path) -> tuple[Bucket, Bucket, Bucket, bool]:
    """Return (strong, weak, unknown, tokens_are_estimated)."""
    strong = Bucket()
    weak = Bucket()
    unknown = Bucket()
    any_estimated = False

    for path in sorted(trace_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"  skip {path.name}: {e}", file=sys.stderr)
            continue

        routing = data.get("routing", {})
        tier = routing.get("tier")
        model = routing.get("routed_model", "unknown")
        prompt, completion, total, estimated = _extract_usage(data)
        latency = _extract_latency(data)
        if estimated:
            any_estimated = True

        bucket = strong if tier == "strong" else weak if tier == "weak" else unknown
        bucket.add(prompt, completion, total, model, latency)

    return strong, weak, unknown, any_estimated


# ------------------------------------------------------------------
# Formatting
# ------------------------------------------------------------------

def _pct(n: int | float, total: int | float) -> str:
    return f"{n / total * 100:.1f}%" if total else "—"


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _fmt_ms(ms: float) -> str:
    if ms >= 1000:
        return f"{ms / 1000:.1f}s"
    return f"{ms:.0f}ms"


def _latency_summary(latencies: list[float]) -> str:
    if not latencies:
        return "—"
    p50 = statistics.median(latencies)
    avg = statistics.mean(latencies)
    if len(latencies) >= 2:
        p95 = sorted(latencies)[int(len(latencies) * 0.95)]
        return f"avg {_fmt_ms(avg)}  p50 {_fmt_ms(p50)}  p95 {_fmt_ms(p95)}"
    return f"avg {_fmt_ms(avg)}  p50 {_fmt_ms(p50)}"


def print_report(
    strong: Bucket,
    weak: Bucket,
    unknown: Bucket,
    *,
    tokens_estimated: bool = False,
    by_model: bool = False,
) -> None:
    total_requests = strong.requests + weak.requests + unknown.requests
    total_tokens = strong.total_tokens + weak.total_tokens + unknown.total_tokens
    all_latencies = strong.latencies_ms + weak.latencies_ms + unknown.latencies_ms

    if total_requests == 0:
        print("No traces found.")
        return

    token_label = "Tokens (estimated)" if tokens_estimated else "Tokens"

    print(f"\n{'=' * 60}")
    print(f"  Trace Breakdown — {total_requests} requests")
    print(f"{'=' * 60}\n")

    # Request breakdown
    print("  Requests")
    print(f"  ├── strong:  {strong.requests:>6}  ({_pct(strong.requests, total_requests)})")
    print(f"  ├── weak:    {weak.requests:>6}  ({_pct(weak.requests, total_requests)})")
    if unknown.requests:
        print(f"  ├── unknown: {unknown.requests:>6}  ({_pct(unknown.requests, total_requests)})")
    print(f"  └── total:   {total_requests:>6}")

    # Token breakdown
    if total_tokens > 0:
        print()
        print(f"  {token_label}")
        print(f"  ├── strong:  {_fmt_tokens(strong.total_tokens):>8}  ({_pct(strong.total_tokens, total_tokens)})")
        print(f"  │   ├── prompt:     {_fmt_tokens(strong.prompt_tokens):>8}")
        print(f"  │   └── completion: {_fmt_tokens(strong.completion_tokens):>8}")
        print(f"  ├── weak:    {_fmt_tokens(weak.total_tokens):>8}  ({_pct(weak.total_tokens, total_tokens)})")
        print(f"  │   ├── prompt:     {_fmt_tokens(weak.prompt_tokens):>8}")
        print(f"  │   └── completion: {_fmt_tokens(weak.completion_tokens):>8}")
        print(f"  └── total:   {_fmt_tokens(total_tokens):>8}")

    # Latency breakdown
    if all_latencies:
        print()
        print("  Latency")
        print(f"  ├── strong:  {_latency_summary(strong.latencies_ms)}")
        print(f"  ├── weak:    {_latency_summary(weak.latencies_ms)}")
        print(f"  └── all:     {_latency_summary(all_latencies)}")

    # Per-model breakdown
    if by_model:
        all_models: dict[str, int] = {}
        for b in (strong, weak, unknown):
            for m, c in b.models.items():
                all_models[m] = all_models.get(m, 0) + c

        print()
        print("  By model")
        for model, count in sorted(all_models.items(), key=lambda x: -x[1]):
            print(f"  ├── {model}")
            print(f"  │     {count} requests ({_pct(count, total_requests)})")

    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan trace directory and report strong/weak token breakdown.",
    )
    parser.add_argument(
        "trace_dir",
        type=Path,
        help="Directory containing trace JSON files",
    )
    parser.add_argument(
        "--by-model",
        action="store_true",
        help="Show per-model request breakdown",
    )
    args = parser.parse_args()

    if not args.trace_dir.is_dir():
        print(f"Error: {args.trace_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    strong, weak, unknown, estimated = scan(args.trace_dir)
    print_report(strong, weak, unknown, tokens_estimated=estimated, by_model=args.by_model)


if __name__ == "__main__":
    main()
