<p align="center">
  <img src="assets/logo.png" alt="Switchyard" width="400">
</p>

# Switchyard

Typed, composable LLM routing and format translation for Python. Route traffic between multiple LLM providers, translate between OpenAI and Anthropic APIs, collect usage statistics, and build profile-backed routing flows — all with strong typing and minimal boilerplate.

**Why Switchyard?** Point coding agents like **Claude Code** and **Codex** at any open-source model — Switchyard transparently translates between OpenAI Chat, Anthropic Messages, and OpenAI Responses formats, so each agent keeps speaking its native API while requests are served by vLLM, NVIDIA NIM, Ollama, or any OpenAI-compatible endpoint. The same proxy can also **route across multiple models** — random splits for A/B benchmarking, signal-driven cascade escalation, or a custom router you wire in.

**The CLI is intentionally minimal**: pick a single model (`--model X`) or layer in a YAML configuration of routes (`--routing-profiles FILE`). Every routing policy lives in YAML — no per-policy subcommands or launcher flags.

## Features

- **Protocol Translation** — convert between OpenAI Chat, Anthropic Messages, and OpenAI Responses formats
- **Multi-Backend Routing** — random routing, LLM-as-classifier routing, signal-driven cascade, RouteLLM cost-optimized routing (requires `switchyard[gpu]`), plan-execute (strong planner + weak executor), or custom routers
- **Strong Types** — typed request/response containers for OpenAI, Anthropic, and Responses APIs
- **Profile-Owned Routing** — typed profiles own routing, backend calls, stats, and translation wiring
- **One-Command Launchers** — `switchyard launch claude`, `switchyard launch codex`, and `switchyard launch openclaw` spin up a local proxy and drop you into the target CLI
- **Statistics & Telemetry** — collect per-request stats (latency, tokens, cost) and export to observability backends
- **Health-Aware Routing** — multi-endpoint routing with automatic fallback on failed backends

## Quick Start

### Install from PyPI (coming soon):

### Install from source local user (requires uv)

```bash
git clone git@github.com:NVIDIA-dev/switchyard.git
cd switchyard
uv tool install --editable '.[server,cli]'
```

### Install from source contributors (requires uv)
```bash
git clone git@github.com:NVIDIA-dev/switchyard.git
cd switchyard
uv sync
uv run switchyard ...
```


### 1. Launch Claude Code, Codex, or OpenClaw through Switchyard

```bash
export NVIDIA_API_KEY="your-nvidia-key"
switchyard launch claude
switchyard launch codex
switchyard launch openclaw
```

With **zero flags**, `launch claude`, `launch codex`, and `launch openclaw` default to **LLM-as-classifier routing** (content-aware, not a coin flip — each turn is rated and dispatched to the right tier) using the validated coding-agent trio:

- **Strong:** Claude Opus 4.7 (`aws/anthropic/bedrock-claude-opus-4-7`)
- **Weak:** Nemotron-3 Super v3 (`nvidia/nvidia/nemotron-3-super-v3`)
- **Classifier:** Gemini 3.5 Flash (`gcp/google/gemini-3.5-flash`)

Override any tier with `--weak-model` / `--classifier-model` / `--profile` / `--classifier-min-confidence`. To opt out of LLM-as-classifier routing entirely, pass `--model` (single-model passthrough) or `--routing-profiles` (a YAML route bundle):

```bash
switchyard launch claude --model nvidia/moonshotai/kimi-k2.5 --base-url https://api.openai.com/v1  # single-model passthrough
switchyard --routing-profiles routes.yaml -- launch claude                                        # YAML route bundle
```

> **Known issue (Claude Code + MCP):** the default strong tier uses Bedrock, which enforces a 64-character `toolSpec.name` cap. Claude Code's MCP bridge auto-injects tool names like `mcp__plugin_microsoft_docs_microsoft_learn__microsoft_code_sample_search` (72 chars), producing `BedrockException` 400s on tool-bearing requests until a request-side tool-name rewriter lands in the chain. If you hit this, swap to a Claude-Code-safe strong tier with `--model azure/anthropic/claude-opus-4-6` or a routing-profile YAML.

Each `launch` starts a local proxy on an auto-picked port, injects the right env vars into the target CLI, and drops you into the interactive shell. Interactive Claude Code and Codex launches show live request/token totals in the status footer. Exit the CLI → proxy shuts down automatically.

#### Supported coding harnesses

| Harness | Status | Entrypoint | Notes |
|---------|--------|------------|-------|
| **Claude Code** | Supported | `switchyard launch claude` | Defaults to LLM-as-classifier routing. See MCP cap caveat above. |
| **OpenAI Codex CLI** | Supported | `switchyard launch codex` | Defaults to LLM-as-classifier routing. Inbound: OpenAI Responses API. |
| **OpenClaw** | Experimental | `switchyard launch openclaw` | Defaults to LLM-as-classifier routing. Inbound: OpenAI Chat Completions. |

Other agent harnesses (Cursor, Aider, etc.) can point at the standalone `switchyard serve` proxy but do not have dedicated launchers today.

### 2. Declare configuration of routes in YAML

For the Python route-bundle serving path, run `switchyard --routing-profiles routes.yaml -- serve`. Write a YAML configuration of routes, and Switchyard registers each one as its own chain on the same port. Every routing policy (random, latency-aware, passthrough, noop) lives in YAML — there are no policy-specific CLI subcommands.

Components-v2 profile configs use the Rust serving path instead:

```bash
switchyard serve --config profiles.yaml --port 4000
```

The two surfaces are intentionally separate: use `--routing-profiles` for route-bundle YAML and `serve --config` for components-v2 YAML/JSON/TOML profile configs.

The client selects a routing profile by setting the model name in the request to match the name set in the routing profile configuration.

``` bash
curl http://localhost:4000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "random-route",
      "messages": [{"role": "user", "content": "hi"}]
    }'

```

```yaml
# routes.yaml — one example per supported route type
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  # type: model — alias a single backend model under a friendlier name.
  fast-nemotron:
    type: model
    target: nvidia/nvidia/nemotron-nano-9b-v2

  # type: passthrough — hydrates the entire backend catalog into /v1/models
  # so a client can pick any of the upstream's models by id.
  nvidia-catalog:
    type: passthrough

  # type: random_routing — weighted coin between two tiers.
  random-route:
    type: random_routing
    fallback_target_on_evict: strong   # required; reroutes on context-window overflow
    strong:
      id: strong
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      id: weak
      model: nvidia/nvidia/nemotron-3-super-v3
    strong_probability: 0.3
    rng_seed: 42                    # optional — makes routing reproducible

  # type: cascade — signal-driven weak/strong escalation per request.
  # Tool-result history is scored; an optional LLM classifier breaks ties.
  signal-cascade:
    type: cascade
    picker: cascade_strong_default     # or cascade_weak_default
    confidence_threshold: 0.7
    fallback_target_on_evict: strong   # required; rewrites picks landing on an evicted target
    strong:
      id: strong
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      id: weak
      model: nvidia/nvidia/nemotron-3-super-v3
    classifier:                        # optional — omit to use signals only
      model: gcp/google/gemini-3.5-flash

  # type: latency_service — picks the lowest-latency healthy endpoint from a pool.
  latency-aware:
    type: latency_service
    latency_service_url: https://latency.internal/v1/latencies
    endpoints:
      - model: nvidia/moonshotai/kimi-k2.5
      - model: nvidia/moonshotai/kimi-k2.6

  # type: deterministic — LLM-as-classifier picks the tier per request.
  # Chain: LLMClassifierRequestProcessor -> SignalTierSelectorRequestProcessor
  #        -> DeterministicRoutingLLMBackend(strong | weak).
  llm-classifier:
    type: deterministic
    profile: coding_agent           # general | coding_agent | openclaw
    fallback_target_on_evict: strong   # required; reroutes on context-window overflow
    classifier:
      model: nvidia/nvidia/llama-3.3-nemotron-super-49b-v1.5
      timeout_secs: 30.0
      min_confidence: 0.6           # tier-selector confidence floor
      fail_open: true               # on classifier error, route to strong
      recent_turn_window: 4          # trailing turns plus first-user/system anchors
      max_request_chars: 16000       # cap serialized request context sent to classifier
      # prompt: |                    # optional; omit for the profile's built-in prompt
      #   Classify this coding-agent request as SIMPLE, MEDIUM, COMPLEX,
      #   REASONING, TOOL_PLANNING, or ABSTAIN. Return JSON only.
    strong:
      id: strong
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      id: weak
      model: nvidia/nvidia/nemotron-3-super-v3

  # type: plan_execute — strong planner decomposes, weak executor continues.
  plan-execute:
    type: plan_execute
    cadence_n: 2                    # plan every N assistant turns
    planner:
      model: azure/anthropic/claude-opus-4-6
    executor:
      model: nvidia/nvidia/nemotron-3-super-v3

  # type: noop — fixed canned response, no LLM call. Useful for proxy benchmarking.
  bench:
    type: noop
```

#### Serve configured routing profiles:

```bash
switchyard --routing-profiles routes.yaml -- serve --port 4000
curl http://localhost:4000/v1/models    # lists every registered route
```

#### Persist default routing configurations

Run `switchyard --routing-profiles routes.yaml -- configure` to parse the YAML and store the routing config in ~/.config/switchyard/config.json. Once saved, `switchyard serve` (and `switchyard launch claude/codex/openclaw`) fall back to the stored configs whenever no `--routing-profiles` CLI flag is passed. Env-var references like `${NVIDIA_API_KEY}` inside the yaml configs are kept verbatim and re-expanded on each load.

```bash
switchyard --routing-profiles routes.yaml -- configure   # snapshots the config
switchyard serve --port 4000                          # uses the saved config
switchyard launch claude                              # also uses the saved config
```

#### routing profiles with --model chains

The global `--routing-profiles` flag works with `switchyard launch claude`, `switchyard launch codex`, and `switchyard launch openclaw` when passed before the `launch` subcommand. The launcher registers its own `--model` chain, then merges the YAML entries on top (YAML wins on id conflict):

```bash
# Configuration only — no --model needed; initial agent model is the first YAML route.
switchyard --routing-profiles routes.yaml -- launch codex

# Single-model launcher + YAML extras layered on top.
switchyard --routing-profiles routes.yaml -- launch codex \
    --model openai/openai/gpt-5.2
```

**Expected behavior:**

- `/v1/models` and the agent's in-app `/model` picker list every YAML route plus the launcher's own `--model` chain.
- YAML routes with the same id as the launcher-registered route override the launcher's chain (YAML wins).
- `--model` is optional when `--routing-profiles` is given; the launcher uses the first registered YAML route as the initial selection.
- The launcher footer always shows the active model with its own request/token counts, plus an aggregate switchyard total. Errors surface inline (e.g. `7 req (2 err)`).
- `/v1/routing/stats` aggregates token usage across every chain in the registry.

#### Routing types — one example per kind

Each route in the config has a `type:` that picks the backend chain. Pick the one that matches the behavior you want:

<details>
<summary><b><code>type: model</code></b> — single-model passthrough under a friendlier id</summary>

```yaml
routes:
  fast-nemotron:
    type: model
    target: nvidia/nvidia/nemotron-nano-9b-v2
```
```bash
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer dummy" -H "Content-Type: application/json" \
  -d '{"model":"fast-nemotron","messages":[{"role":"user","content":"hi"}]}'
```
Use when you want stable client-facing route names that aren't tied to upstream id renames.
</details>

<details>
<summary><b><code>type: passthrough</code></b> — forward as-is, with catalog hydration</summary>

```yaml
routes:
  nvidia-catalog:
    type: passthrough            # GET /v1/models is hydrated from the upstream
```
```bash
curl http://localhost:4000/v1/models | jq '.data[].id' | head
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer dummy" -H "Content-Type: application/json" \
  -d '{"model":"nvidia/moonshotai/kimi-k2.5","messages":[{"role":"user","content":"hi"}]}'
```
Use to expose the upstream's whole catalog through Switchyard without listing each model by hand.
</details>

<details>
<summary><b><code>type: random_routing</code></b> — weighted coin between strong/weak tiers</summary>

```yaml
routes:
  random-router:
    type: random_routing
    fallback_target_on_evict: strong   # required; reroutes on context-window overflow
    strong:
      id: strong
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      id: weak
      model: nvidia/nvidia/nemotron-3-super-v3
    strong_probability: 0.3
    rng_seed: 42                 # optional — reproducible decisions
```
```bash
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer dummy" -H "Content-Type: application/json" \
  -d '{"model":"random-router","messages":[{"role":"user","content":"explain entropy"}]}'
```
Use for A/B traffic splits or strong/weak cost-vs-quality sweeps in benchmarks.
</details>

<details>
<summary><b><code>type: cascade</code></b> — signal-driven weak/strong escalation per request</summary>

```yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  signal-cascade:
    type: cascade
    picker: cascade_strong_default     # or cascade_weak_default
    confidence_threshold: 0.7
    fallback_target_on_evict: strong   # required; rewrites picks landing on an evicted target
    strong:
      id: strong
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      id: weak
      model: nvidia/nvidia/nemotron-3-super-v3
    classifier:                        # optional — omit to use signals only
      model: gcp/google/gemini-3.5-flash
```
```bash
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer dummy" -H "Content-Type: application/json" \
  -d '{"model":"signal-cascade","messages":[{"role":"user","content":"fix the failing test"}]}'
```
Use when the strong tier should handle exploration / error recovery and the weak tier the mechanical implementation phase. See [cascade_routing.md](docs/cascade_routing.md) for picker layers, signal dimensions, and calibration.
</details>

<details>
<summary><b><code>type: latency_service</code></b> — pick the lowest-latency healthy endpoint</summary>

```yaml
routes:
  latency-aware:
    type: latency_service
    latency_service_url: https://latency.internal/v1/latencies
    endpoints:
      - model: nvidia/moonshotai/kimi-k2.5
      - model: nvidia/moonshotai/kimi-k2.6
```
```bash
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer dummy" -H "Content-Type: application/json" \
  -d '{"model":"latency-aware","messages":[{"role":"user","content":"hi"}]}'
```
Use when you have multiple equivalent endpoints behind a latency probe and want auto-failover.
</details>

<details>
<summary><b><code>type: deterministic</code></b> — LLM-as-classifier picks the tier per request</summary>

```yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  llm-classifier:
    type: deterministic
    profile: coding_agent        # general | coding_agent | openclaw
    fallback_target_on_evict: strong   # required; reroutes on context-window overflow
    classifier:
      model: nvidia/nvidia/llama-3.3-nemotron-super-49b-v1.5
      timeout_secs: 30.0
      min_confidence: 0.6        # tier-selector confidence floor
      fail_open: true            # on classifier error, route to strong
      recent_turn_window: 4       # trailing turns plus first-user/system anchors
      max_request_chars: 16000    # cap serialized request context sent to classifier
      # prompt: |                 # optional; omit for the profile's built-in prompt
      #   Classify this coding-agent request as SIMPLE, MEDIUM, COMPLEX,
      #   REASONING, TOOL_PLANNING, or ABSTAIN. Return JSON only.
    strong:
      id: strong
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      id: weak
      model: nvidia/nvidia/nemotron-3-super-v3
```
```bash
# Coding task → classifier picks strong (kimi-k2.5)
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer dummy" -H "Content-Type: application/json" \
  -d '{"model":"llm-classifier","messages":[{"role":"user","content":"Write a Python function to compute fibonacci(n) iteratively."}],"max_tokens":200}'

# Simple math → classifier picks weak (nemotron-3-super-v3)
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer dummy" -H "Content-Type: application/json" \
  -d '{"model":"llm-classifier","messages":[{"role":"user","content":"What is 2+2? Reply with just the number."}],"max_tokens":50}'
```
Use when you want input-dependent routing without training a router (the classifier is an off-the-shelf LLM).
`classifier.prompt` overrides the selected profile's built-in classifier prompt; leave it unset or
blank to use the built-in prompt. `classifier.max_request_chars` caps the serialized request
summary sent to the classifier before truncation, so benchmark and production routes can keep
classifier cost and context exposure stable. Baseline runs record the effective prompt, its SHA-256
digest, `max_request_chars`, and `recent_turn_window` in `run_manifest.json` under
`server.classifier_prompts`.
</details>

<details>
<summary><b><code>type: plan_execute</code></b> — strong planner decomposes, weak executor continues</summary>

```yaml
routes:
  plan-execute:
    type: plan_execute
    cadence_n: 2                 # plan every N assistant turns
    disable_reasoning: false     # planner extra_body thinking toggle (optional)
    fail_open: true              # planner errors fall through to the executor (optional)
    planner:                     # defaults to azure/anthropic/claude-opus-4-6
      model: azure/anthropic/claude-opus-4-6
      api_key: ${OPENAI_API_KEY}
      base_url: https://api.openai.com/v1
    executor:                    # defaults to nvidia/nvidia/nemotron-3-super-v3
      model: nvidia/nvidia/nemotron-3-super-v3
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
```
```bash
# Serve the bundle, or pass it to a launcher:
switchyard --routing-profiles routes.yaml -- launch codex
```
Use when planning is the high-leverage step worth a strong model and the decomposed steps are mechanical enough for a cheap executor. Omit `planner`/`executor` to fall back to the shipping preset (planner `azure/anthropic/claude-opus-4-6`, executor `nvidia/nvidia/nemotron-3-super-v3`, cadence 2).
</details>

<details>
<summary><b><code>type: noop</code></b> — fixed canned response, no LLM call</summary>

```yaml
routes:
  bench:
    type: noop
```
```bash
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer dummy" -H "Content-Type: application/json" \
  -d '{"model":"bench","messages":[{"role":"user","content":"anything"}]}'
```
Use for proxy-overhead benchmarking — isolates Switchyard's own latency from upstream LLM time.
</details>

See the [Route Configuration schema](./switchyard/cli/route_bundle.py) for every supported field on each type.

### 3. Use as a Python library

```python
import asyncio

from switchyard import ChatRequest, PassthroughProfileConfig, ProfileSwitchyard

switchyard = ProfileSwitchyard(PassthroughProfileConfig(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
).build())

async def main():
    request = ChatRequest.openai_chat({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
    })
    response = await switchyard.call(request)
    # call() returns a JSON-compatible dict in the OpenAI Chat Completions shape.
    print(response["choices"][0]["message"]["content"])

asyncio.run(main())
```

## Architecture

Switchyard routes requests through a **staged chain**:

```
request-side component* → LLMBackend → response-side component* → TranslationEngine
```

Each stage has one async method shape:

| Stage | Method | Purpose |
|------|--------|---------|
| Request-side component | `async process(ctx, request)` | Pre-process request (auth, routing decisions, rate-limiting) |
| `LLMBackend` | `async call(ctx, request)` | Make the actual LLM API call |
| Response-side component | `async process(ctx, response)` | Post-process response (logging, stats collection) |
| `TranslationEngine` | `async translate(ctx, request, response)` | Convert response to client's inbound format |

Request and response types are **strongly typed** (`ChatRequest`, `ChatResponse` with OpenAI/Anthropic/Responses subtypes), so you get IDE autocompletion and type checking across the chain.

**Profiles** pre-wire common configurations (passthrough, random routing, etc.) under `switchyard/lib/profiles/`.

For details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Installation Options

Install from PyPI:

```bash
pip install switchyard
```

Optional extras:

```bash
pip install "switchyard[server]"   # FastAPI / Uvicorn HTTP endpoints
pip install "switchyard[cli]"      # Interactive CLI launchers (Claude / Codex)
pip install "switchyard[all]"      # Everything above
```

See [INSTALLATION.md](INSTALLATION.md) for a full breakdown of what each extra adds.

## Documentation

- **[GETTING_STARTED.md](docs/GETTING_STARTED.md)** — step-by-step setup, first request, troubleshooting
- **[CLI_REFERENCE.md](docs/CLI_REFERENCE.md)** — canonical reference for every `switchyard` subcommand and flag
- **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** — chain internals, custom processors, extending Switchyard
- **[cascade_routing.md](docs/cascade_routing.md)** — signal-driven weak/strong cascade routing: picker layers, signal dimensions, and calibration data.
- **[METRICS_REFERENCE.md](docs/METRICS_REFERENCE.md)** — every Prometheus metric on `/metrics`, with PromQL recipes and triage cheatsheet. Pairs with [`examples/prometheus/`](examples/prometheus/) for drop-in scrape config + alert rules.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — dev setup, testing, CI gates, PR process
- **[DEVELOPMENT.md](DEVELOPMENT.md)** — project structure, benchmarks, conventions
- **[AGENTS.md](AGENTS.md)** — full design philosophy and architectural patterns

## Supported Providers

- **OpenAI** — Chat Completions API
- **Anthropic** — Claude Messages API
- **OpenAI Responses API** — structured output / reasoning
- **OpenAI-compatible APIs** — vLLM, Ollama, Azure, etc. (anything with `/v1/chat/completions`)

## Requirements

- Python 3.12+
- macOS or Linux
- API keys for your chosen backend (OpenAI, Anthropic, etc.)

## Community

- **Issues** — [GitHub Issues](https://github.com/NVIDIA-dev/switchyard/issues)
- **Code of Conduct** — [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Contributing** — [CONTRIBUTING.md](CONTRIBUTING.md)

## License

[Apache 2.0 License](LICENSE) — copyright NVIDIA Corporation
