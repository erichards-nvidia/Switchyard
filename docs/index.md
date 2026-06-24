# Switchyard Documentation

Switchyard is a typed, composable control plane for LLM traffic. It routes requests across backends, translates between OpenAI and Anthropic wire formats, and exposes reusable Python components for production proxy deployments.

## Start here

- [Getting Started](getting_started.md) — install Switchyard, run a proxy, and make your first request.
- [CLI Reference](cli_reference.md) — every `switchyard` subcommand and flag in one place.
- [Architecture](architecture.md) — understand the four-role chain and how to extend it.
- [Random Routing](routing_algorithms/random_routing.md) — fixed strong/weak traffic splits for A/B tests and benchmark baselines.
- [LLM Classifier Routing](routing_algorithms/llm_classifier_routing.md) — content-aware strong/weak routing with a classifier model and deterministic tier policy.
- [Latency Service Routing](routing_algorithms/latency_service_routing.md) — how the latency-aware router picks the lowest-latency healthy endpoint, with config and observability.
- [Metrics Reference](metrics_reference.md) — every Prometheus metric on `/metrics`, label semantics, PromQL recipes, triage cheatsheet.
- [Error Events to Loki](error_events_loki.md) — ship per-event upstream failures to Loki/Grafana: the JSON contract, the timestamp pipeline, and LogQL panels.
- [Cascade Routing](routing_algorithms/cascade_routing.md) — signal-driven weak/strong cascade with calibration data and ready-to-copy configs.
- [Claude Code Model Picker](claude_code_model_picker.md) — how the claude launcher auto-aliases every route under a `claude-` prefix for the `/model` picker.

## Build the docs locally

```bash
cd docs
make env
make live
```

The live site runs at <http://127.0.0.1:8000>.
