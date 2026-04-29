<p align="center">
  <img src="assets/logo.png" alt="Nemo Switchyard" width="400">
</p>

# Nemo Switchyard: The Extensible Control Plane for LLM Traffic

Switchyard is a specialized library designed to decouple enterprise applications from specific LLM providers. Rather than being a monolithic tool, Switchyard acts as a high-performance orchestration layer that intercepts traffic and provides the infrastructure to transition from costly, closed-source models to a diversified, open-source ecosystem.

### The "Bring Your Own Logic" Architecture

Switchyard is built as a modular hook system. We provide the robust "pipes" and interception points, allowing you to plug in your preferred external solutions.

- **Router Loading (Not Router Implementation):** Switchyard does not dictate what router is used to route your traffic. Instead, it provides the loading mechanism to integrate external routers, allowing you to execute complex, custom logic to determine where a request should land.

- **Evaluation Hooks:** We don't define what a "good" response looks like. Switchyard offers evaluation hooks to seamlessly export data to external benchmarking tools or trigger automated evaluation pipelines in real time.

- **Universal Compatibility:** Whether your team is using OpenCode, Claude Code, or custom agent workflows, Switchyard acts as a transparent intermediary that captures and directs traffic without breaking the developer loop.

## Features

- **One-command Launchers** — Configure NVIDIA Inference Hub once, then launch Claude Code or Codex through Switchyard with a local proxy automatically managed for you.
- **Random Routing Presets** — Built-in strong/weak model pairs with weighted routing for cost optimisation.
- **Standalone Proxy Server** — Drop-in OpenAI / Anthropic / Responses endpoint for any compatible client.
- **Protocol Translation** — Bidirectional conversion between OpenAI and Anthropic API formats so any client can talk to any backend.
- **RL Data Logging** — Capture streaming and non-streaming conversation traces for reinforcement learning.
- **A/B Model Comparison** — Sample traffic to compare two models with offline analysis.
- **Benchmark Suite** — Evaluate proxy overhead across BFCL, HLE, GAIA, TerminalBench, and SWE-bench.

## Requirements

- Python 3.10+
- macOS or Linux

## Installation

Install from NVIDIA's internal Artifactory PyPI registry. Pick whichever
installer you already have. **`pip` must be ≥ 25** — older pip versions
mis-parse the wheel's `extra == "..."` markers and fail with
`InvalidVersion: 'gpu'`.

### Option A — `pip` (upgrade first if needed)

```bash
python -m pip install --upgrade pip
pip install nemo-switchyard \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

### Option B — [`uv`](https://github.com/astral-sh/uv)

`uv pip` is unaffected by the pip <25 metadata bug, so this works out of the
box.

```bash
uv pip install nemo-switchyard \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

---

There are three ways to use Switchyard. Pick the one that matches your task:

1. **[Launch a coding harness](#1-launch-a-coding-harness)** — one command, local proxy spun up for you, optional cost-saving routing. **The headline feature.**
2. **[Run as a proxy server](#2-run-as-a-proxy-server)** — start a long-lived HTTP endpoint and point any OpenAI / Anthropic / Responses client at it.
3. **[Use as a Python library](#3-use-as-a-python-library)** — import classes and build your own request chains inside another service.

<br>

---

<br>

## 1. Launch a coding harness

> **The headline feature.** Configure once, then launch Claude Code or Codex through Switchyard with one command.

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"

# Save provider settings and choose launch defaults.
nemo-switchyard configure

# Start a local proxy and launch Claude Code through it.
nemo-switchyard launch claude

# Start a local proxy and launch Codex through it.
nemo-switchyard launch codex

# Launch Claude Code with a 50/50 strong/weak routing preset.
nemo-switchyard launch claude --preset opus_kimi --strong-probability 0.5
```

`configure` stores non-secret defaults in
`~/.config/nemo-switchyard/config.json` and API keys in
`~/.config/nemo-switchyard/credentials.json`. Credentials are stored separately
with owner-only file permissions. The default provider is NVIDIA Inference Hub
at `https://inference-api.nvidia.com/v1`.

You can also pass one-off values without saving new launch defaults:

```bash
nemo-switchyard launch claude \
  --model azure/anthropic/claude-opus-4-7

nemo-switchyard launch claude \
  --preset opus_kimi \
  --strong-probability 0.5

nemo-switchyard launch codex \
  --model <model-id>
```

### Random-routing presets

Each preset names a fixed strong+weak model pair. All presets default to a
50/50 split — override with `--strong-probability`. All route through NVIDIA
Inference Hub by default (`https://inference-api.nvidia.com/v1`).

- `opus_nemotron_super` — Claude Opus 4.6 (Bedrock) + Nemotron-3 Super v3. Flagship pair.
- `gpt5_nemotron_super` — GPT-5.2 + Nemotron-3 Super v3.
- `opus_kimi` — Claude Opus 4.6 (Azure) + Moonshot Kimi K2.6. Recommended for Claude Code with MCP — Azure dodges Bedrock's 64-char `toolSpec.name` cap.
- `opus_minimax` — Claude Opus 4.6 (Bedrock) + MiniMax M2.7.
- `opus_47_nemotron_super` — Claude Opus 4.7 (Bedrock) + Nemotron-3 Super v3. Newer Opus generation; routing sweet spot less established than 4.6.
- `opus_47_kimi` — Claude Opus 4.7 (Bedrock) + Moonshot Kimi K2.6. No Azure 4.7 yet — hits Bedrock MCP tool-name cap on Claude Code.
- `opus_47_minimax` — Claude Opus 4.7 (Bedrock) + MiniMax M2.7.

### Configuration flags

```bash
# Print current saved config (API keys redacted).
nemo-switchyard configure --show

# Delete saved config and credentials.
nemo-switchyard configure --reset

# Only configure Claude Code defaults (skip Codex).
nemo-switchyard configure --target claude

# Only configure Codex defaults (skip Claude Code).
nemo-switchyard configure --target codex

# Skip the GET /models lookup; keep whatever model id you pass explicitly
# or already have saved.
nemo-switchyard configure --no-model-discovery

# Disable the interactive terminal model picker; use plain text prompts
# (good for scripted / CI setup).
nemo-switchyard configure --no-tui
```

### Codex notes

The Codex launcher injects a temporary Codex provider configuration scoped to
that process — it does not edit `~/.codex/config.toml`.

Forward arguments to Codex after `--`:

```bash
nemo-switchyard launch codex -- --version
nemo-switchyard launch codex -- exec "say hello"
```

### Validate the coding-agent setup

Use `verify` before a first launch, after changing credentials, or in CI. It
runs the same proxy construction path as the launchers and prints a step-by-step
checklist with a final `PASS` or `FAIL` line.

Hosted NVIDIA Inference Hub path:

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"

# Backend + Switchyard proxy only. No Claude Code or Codex binary needed.
nemo-switchyard verify proxy --model nvidia/moonshotai/kimi-k2.6

# Full Claude Code path. Requires the `claude` binary.
nemo-switchyard verify claude --model aws/anthropic/bedrock-claude-opus-4-7

# Full Codex path. Requires the `codex` binary.
nemo-switchyard verify codex --model nvidia/moonshotai/kimi-k2.6
```

Local OpenAI-compatible endpoint path:

```bash
# Example: vLLM / SGLang / local gateway serving OpenAI-compatible /v1 routes.
nemo-switchyard verify proxy \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key dummy \
  --model <served-model-id>

nemo-switchyard launch claude \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key dummy \
  --model <served-model-id>

nemo-switchyard launch codex \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key dummy \
  --model <served-model-id>
```

The success signal is the final summary:

```text
verify proxy: PASS (model=nvidia/moonshotai/kimi-k2.6, ...)
verify claude: PASS (model=aws/anthropic/bedrock-claude-opus-4-7, ...)
verify codex: PASS (model=nvidia/moonshotai/kimi-k2.6, ...)
```

The proxy round-trip step also reports input/output token counts. During an
interactive `launch claude` session, the status footer shows request and token
totals. To inspect the same data as JSON, use the proxy port from the launch
banner:

```bash
curl -s http://127.0.0.1:<port>/v1/routing/stats | python3 -m json.tool
```

For random routing, the stats response includes `models` and tier labels such as
`strong` and `weak`, so you can confirm traffic is splitting across the selected
route.

### Troubleshooting harness/model compatibility

Switchyard can translate requests and pick routes, but not every coding harness,
API wire format, provider path, and model deployment supports the same features.
Most failures are easier to debug if you separate those four pieces first:

| Symptom | Likely cause | What to try |
|---------|--------------|-------------|
| 400 mentioning `thinking`, `output_config`, or `reasoning_effort` | The model expects a different thinking/reasoning shape than the harness or provider translation emitted | Use an Anthropic-native route when the model needs Anthropic thinking fields, or disable/pass through reasoning controls for that route. |
| 400 mentioning context length, prompt length, or max tokens | The target model has a smaller context window or stricter `input + max_tokens` accounting | Lower output-token caps, trim history, or route long-context traffic to a larger-context model. |
| 400 mentioning `toolSpec.name` or tool schema | Provider-specific tool limits, especially Bedrock's 64-character tool-name cap with long MCP tool names | Use `--preset opus_kimi` for Claude Code with MCP, shorten tool names, or simplify JSON schemas. |
| Tool calls work on one model but fail on another | Tool-call transcripts and tool-choice modes are not lossless across OpenAI Chat, Responses, and Anthropic Messages | Prefer the harness's native wire format for heavy tool use and smoke-test real tool calls. |
| Native `/v1/messages` probe succeeds but a model still fails | The endpoint exists, but that model group may not support that wire format | Set an explicit backend format or use the auto-format fallback path. |
| Streaming works but usage or cost is missing | Providers report streaming usage differently | Treat missing streaming usage as an observability gap and confirm billing with provider-side usage when it matters. |
| Claude Code shows an auth conflict warning | Claude sees both `ANTHROPIC_AUTH_TOKEN` and a `/login` managed key | It is usually safe to ignore for Switchyard-routed sessions; only unset the token if you want Claude's normal login-managed key path. |

For the deeper compatibility matrix, see the
[harness/model compatibility guide](docs/HARNESS_MODEL_COMPATIBILITY.md).

<br>

---

<br>

## 2. Run as a proxy server

> **For when something else needs an HTTP endpoint.** Stand up a long-lived OpenAI / Anthropic / Responses proxy and point benchmarks, OpenCode, a custom app, or an RL collector at it.

```bash
# Direct proxy to one OpenAI-compatible backend. Serves OpenAI Chat,
# OpenAI Responses, and Anthropic Messages endpoints simultaneously.
nemo-switchyard passthrough --port 4000
nemo-switchyard passthrough --inbound both --port 4000

# Weighted strong/weak routing with a preset.
nemo-switchyard random-routing \
  --preset opus_nemotron_super \
  --strong-probability 0.5 \
  --port 4000

# Manual strong/weak routing (no preset).
nemo-switchyard random-routing \
  --strong-model openai/openai/openai/gpt-5.2 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
  --strong-probability 0.5 \
  --port 4000
```

| Subcommand | Description | Use With |
|------------|-------------|----------|
| `passthrough` | Direct proxy to a single OpenAI-compatible backend (serves OpenAI Chat, Responses, and Anthropic Messages simultaneously) | OpenAI clients, Codex, Claude Code, OpenCode |
| `random-routing` | Weighted-coin strong/weak routing | TerminalBench, PinchBench, SWE-bench |
| `verify {proxy,claude,codex}` | E2E install checklist (pass/fail per step) | Smoke tests, CI readiness |

### RL logging

Capture every request/response as a JSON trace. Useful for collecting RL
training data from a live workload. RL logging is currently exposed via the
legacy `nemo-switchyard-v1 passthrough` command:

```bash
export OPENAI_API_KEY="your-nvidia-api-key"

nemo-switchyard-v1 passthrough \
  --inbound anthropic \
  --port 8080 \
  --base-url "https://integrate.api.nvidia.com/v1" \
  --model "nvidia/openai/gpt-oss-120b" \
  --enable-rl-logging \
  --rl-log-dir "./traces"

# Point Claude Code (or any Anthropic-compatible client) at the proxy.
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
claude "Your prompt here"
```

### Backward-compat wrappers

Older entry-point names still work for callers wired to them:

```bash
nemo-switchyard-openai --port 4000
nemo-switchyard-anthropic --port 4000
nemo-switchyard-opencode --port 4000
```

<br>

---

<br>

## 3. Use as a Python library

> **For embedding Switchyard inside another Python service.** Import classes, compose strategy chains, and call `.completion()` / `.acompletion()` directly.

### Basic completion (OpenAI client strategy)

```python
from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.strategy import NemoSwitchyardOpenAIClientStrategy

config = NemoSwitchyardOpenAIClientStrategyConfig(
    api_key="your-api-key",
    base_url="https://api.openai.com/v1",
    model="gpt-4",
)

strategies = [NemoSwitchyardOpenAIClientStrategy(config)]
switchyard = NemoSwitchyard(strategies)

# Synchronous
response = switchyard.completion(
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)

# Asynchronous
response = await switchyard.acompletion(
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### RouteLLM (cost optimisation)

Requires `pip install 'nemo-switchyard[gpu]'` and `OPENAI_API_KEY` set.

```python
from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardRouteLLMStrategy,
    NemoSwitchyardRouteLLMStrategyConfig,
)

config = NemoSwitchyardRouteLLMStrategyConfig(
    router_type="mf",
    strong_model="gpt-4",
    weak_model="gpt-3.5-turbo",
    threshold=0.5,
)

strategies = [NemoSwitchyardRouteLLMStrategy(config)]
switchyard = NemoSwitchyard(strategies)

response = switchyard.completion(
    messages=[{"role": "user", "content": "What is 2+2?"}]
)
```

### Model comparison (A/B testing)

```python
from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardModelComparisonStrategy,
    NemoSwitchyardModelComparisonStrategyConfig,
    NemoSwitchyardOpenAIClientStrategyConfig,
    NemoSwitchyardRequestBufferStrategy,
)

config = NemoSwitchyardModelComparisonStrategyConfig(
    base_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
        api_key="...", model="gpt-4o"
    ),
    comparison_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
        api_key="...", model="gpt-4o-mini"
    ),
    sampling_rate=0.1,
    log_dir="./logs/model_comparison",
)

strategies = [
    NemoSwitchyardRequestBufferStrategy(),
    NemoSwitchyardModelComparisonStrategy(config),
]
switchyard = NemoSwitchyard(strategies)

response = switchyard.completion(messages=[...])
```

### Strategy chaining

Strategies execute in order. Place translation strategies at the edges and the LLM call strategy in the middle:

```python
from nemo_switchyard import NemoSwitchyard
from nemo_switchyard.strategy import (
    NemoSwitchyardAnthropicToOpenAIStrategy,
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardOpenAIToAnthropicStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardDebugStrategy,
)

strategies = [
    NemoSwitchyardDebugStrategy(debug_config),             # Log input
    NemoSwitchyardAnthropicToOpenAIStrategy(config),       # Translate request
    NemoSwitchyardRequestBufferStrategy(),                 # Buffer for logging
    NemoSwitchyardOpenAIClientStrategy(openai_config),     # Make LLM call
    NemoSwitchyardStreamingDataLoggingStrategy(log_config),# Log traces
    NemoSwitchyardOpenAIToAnthropicStrategy(config),       # Translate response
    NemoSwitchyardDebugStrategy(debug_config),             # Log output
]
switchyard = NemoSwitchyard(strategies)
```

---

## Reference

### Available strategies

#### LLM provider strategies
| Strategy | Description |
|----------|-------------|
| `OpenAIClientStrategy` | Direct OpenAI SDK client with custom `base_url` support (NVIDIA NIM, Azure, vLLM) |
| `RouteLLMStrategy` | Intelligent routing between strong/weak models based on query complexity |

#### Translation strategies
| Strategy | Description |
|----------|-------------|
| `AnthropicToOpenAIStrategy` | Convert Anthropic Messages API requests to OpenAI Chat Completions format |
| `OpenAIToAnthropicStrategy` | Convert OpenAI responses back to Anthropic Messages format |

#### Logging strategies
| Strategy | Description |
|----------|-------------|
| `StreamingDataLoggingStrategy` | Capture streaming responses as JSON traces (one file per request) |
| `StatsStrategy` | Track and accumulate token usage statistics |

#### Utility strategies
| Strategy | Description |
|----------|-------------|
| `ModelComparisonStrategy` | A/B test two models; sample traffic, log both responses for offline comparison |
| `RequestBufferStrategy` | Store original request in context for downstream strategies |
| `DebugStrategy` | Print request/response to terminal |
| `NoOpStrategy` | Pass-through (testing/placeholder) |

### Log processors

The streaming data logging strategy supports pluggable processors for formatting log entries:

| Processor | Format | Use Case |
|-----------|--------|----------|
| `MessageHistoryProcessor` | Conversation history with messages, tools, token counts | General RL training data |
| `PairProcessor` | Request-response pairs with session/request IDs, system info | OpenCode trace collection |

### Environment variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for OpenAI or compatible APIs |
| `OPENAI_API_BASE` / `OPENAI_BASE_URL` | Base URL for OpenAI-compatible API |
| `ANTHROPIC_API_KEY` | API key for Anthropic Claude |
| `NVIDIA_API_KEY` | API key for NVIDIA inference API |
| `NVIDIA_BASE_URL` | Base URL override for NVIDIA-compatible API |
| `TARGET_MODEL` | Override the target model |

### Documentation

- [OpenCode Server Manual](docs/run_switchyard_opencode_manual.md)
- [Anthropic Server Manual](docs/run_switchyard_anthropic_manual.md)
- [Claude Code Routing](docs/claude_code_routing.md)
- [Harness and Model Compatibility](docs/HARNESS_MODEL_COMPATIBILITY.md)
- [Development Guide](DEVELOPMENT.md) — for contributing to Nemo Switchyard

### Claude Code notes

PinchBench shows 50/50 random routing achieves 90.0% top accuracy vs 88.7%
all-strong — quality indistinguishable from direct Opus 4.6.

For Claude Code with MCP servers attached, prefer the `opus_kimi` preset:
the Azure-hosted Opus dodges Bedrock's 64-character `toolSpec.name` cap that
breaks long MCP tool names like
`mcp__plugin_microsoft_docs_microsoft_learn__microsoft_code_sample_search`.

See [docs/claude_code_routing.md](docs/claude_code_routing.md) for additional
background and recipe details.

### License

MIT
