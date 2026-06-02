# Deterministic Router Design

## Goal

Build a deterministic router that sends each request to the right LLM using clear, repeatable
rules. The router should not call another model to decide where traffic goes, and it should not use
randomness. Given the same request and the same router configuration, it should always make the
same decision.

Conceptually, the router is split into three layers:

```text
1. Extract signals from the request
2. Analyze those signals and make a routing decision
3. Send the request to the selected LLM using existing Switchyard code
```

## Layer 1: Signal Extraction

Possible class name: `SignalExtractionRequestProcessor`

This layer turns the raw request into a compact set of facts. It does not choose a model. It only
describes the request in a consistent way for the routing layer.

Examples of signals:

- Size and shape: short or long, streaming or non-streaming, simple or multi-turn.
- Content type: code, logs, diffs, tool calls, structured output, or plain text.
- Task type: summarization, planning, debugging, reasoning, or code changes.
- Constraints: cost, latency, user tier, policy labels, or required model capability.

Every signal should be explainable from the request itself.

## Layer 2: Signal Analysis and Router Decision

Possible class name: `DeterministicRoutingRequestProcessor`

This layer applies ordered rules to the extracted signals and produces one routing decision: the
target tier or model, plus a short reason.

Example decisions:

- Send complex, long, risky, or strict-output tasks to a stronger model.
- Send short, low-risk, conversational, or simple summarization tasks to a cheaper or faster model.
- Send capability-specific requests to a model or backend that supports that capability.
- Use a configured default route when no rule clearly matches.

Rules must have explicit priority so conflicts resolve the same way every time. The decision should
be inspectable in logs and stats.

## Layer 3: Request Delivery

Possible class name: `DeterministicRoutingLLMBackend`, or reuse the existing `MultiLLMBackend`

This layer executes the decision. It does not re-score the request or duplicate routing rules. It
sends the request to the selected LLM.

This is where the design should reuse Switchyard's existing machinery:

- Existing backend classes make the LLM call.
- Existing format translation keeps OpenAI, Anthropic, and Responses-style clients working.
- Existing response translation returns the format the client expects.
- Existing stats and logging record model, route reason, latency, and usage.

If a new backend class is needed, it should be a thin wrapper around the existing multi-backend
pattern. Keeping this layer thin keeps routing logic separate from backend execution.

## Why Split the Router This Way?

The split keeps each part easy to test and change:

- Signal extraction can improve without changing routing rules.
- Routing rules can change without touching backend calling code.
- Backend delivery can reuse existing Switchyard behavior instead of creating a new LLM call path.

This gives us a router that is predictable, inspectable, and practical to ship incrementally.

## Production Promotion

The chain graduated from `switchyard.experimental.deterministic_routing` to `switchyard.lib.backends.deterministic_routing_llm_backend` + `switchyard.lib.processors.llm_classifier`
after end-to-end validation on Terminal-Bench Lite (88.0% solve vs 84.9% force-strong at ~−25%
cost on the 100-task `openthoughts-tblite@2.0` sweep at 2026-05). Concrete shipping artifacts:

- **Factory** — `switchyard/lib/factories/deterministic_routing/factory.py` (`DeterministicRoutingFactory`).
- **Config** — `switchyard/lib/factories/deterministic_routing/config.py` (`DeterministicRoutingConfig`).
- **Preset** — `switchyard/lib/factories/deterministic_routing/deterministic_routing_presets.py`
  (`DeterministicRoutingPresets.coding_agent_default` returns the validated trio).
- **Recipe** — `SwitchyardRecipes.deterministic_routing_recipe(config)` in
  `switchyard/lib/recipes.py`.
- **Launcher CLI** — `switchyard launch claude` and
  `switchyard launch codex` (LLM-classifier routing is their default).

Benchmark runs now go through `benchmark/run-baseline.sh` with a checked-in
`switchyard serve --routing-profiles ...` profile so each run captures a manifest and
profile snapshot.
