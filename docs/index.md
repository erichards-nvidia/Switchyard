# Switchyard Documentation

Switchyard is a typed, composable control plane for LLM traffic. It routes requests across backends, translates between OpenAI and Anthropic wire formats, and exposes reusable Python components for production proxy deployments.

## Start here

- [Getting Started](GETTING_STARTED.md) — install Switchyard, run a proxy, and make your first request.
- [CLI Reference](CLI_REFERENCE.md) — every `switchyard` subcommand and flag in one place.
- [Architecture](ARCHITECTURE.md) — understand the four-role chain and how to extend it.
- [Metrics Reference](METRICS_REFERENCE.md) — every Prometheus metric on `/metrics`, label semantics, PromQL recipes, triage cheatsheet.
- [Claude Code Routing](claude_code_routing.md) — route Claude Code traffic through Switchyard for cost-aware model selection.

## Build the docs locally

```bash
cd docs
make env
make live
```

The live site runs at <http://127.0.0.1:8000>.
