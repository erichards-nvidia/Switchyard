# Claude Code Routing with Switchyard

Route Claude Code traffic through Switchyard for cost-optimized routing between strong and weak models via NVIDIA Inference Hub.

## Installation

The package is published to PyPI and can be installed with pip.

### Default install is slim

The default install is ~64 MB and covers the hot paths: `launch claude` (random-routing is a lightweight reimplementation that doesn't require RouteLLM), `passthrough`, and basic translation. **No torch, no transformers, no huggingface, no langgraph** — those live in optional extras and only get pulled in when you explicitly opt in.

| What you want to run | Install command |
|---|---|
| `switchyard launch claude`, `passthrough` | `pip install switchyard` |
| FastAPI server endpoints | `pip install 'switchyard[server]'` |
| Interactive CLI / launchers | `pip install 'switchyard[cli]'` |
| RouteLLM strong/weak routing | `pip install 'switchyard[gpu]'` |
| Everything | `pip install 'switchyard[all]'` |

Extras compose — combine any of the above in one command with commas.

### Install from PyPI

```bash
pip install switchyard
```

Or with optional dependencies:

```bash
pip install 'switchyard[server,cli]'
```

### Install from source

```bash
git clone https://github.com/NVIDIA-dev/switchyard.git
cd switchyard
uv pip install .
```

## Quick Start

One command, one terminal:

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"
switchyard launch claude --model nvidia/moonshotai/kimi-k2.5
```

Switchyard starts a passthrough proxy on an auto-picked free local port, spawns `claude` against it with the right env vars preset, and drops you straight into the Claude Code interactive shell. Exit claude → proxy shuts down automatically.

Swap `--model` for any model NVIDIA Inference Hub exposes, e.g. `aws/anthropic/bedrock-claude-opus-4-7`.

## How It Works

At startup, `launch claude` probes `{--base-url}/v1/messages` once to decide how to route traffic:

- **Native mode** (backend accepts `/v1/messages` — e.g. `aws/anthropic/*`, `azure/anthropic/*` on Inference Hub): the chain uses `AnthropicNativeBackend`. Anthropic-shaped requests from Claude Code go through with zero translation, full fidelity for Anthropic-native features (prompt caching, extended thinking, `context_management`, `container`, etc.).
- **Translation mode** (OpenAI-only backends — e.g. `nvidia/moonshotai/kimi-k2.5`): the chain falls back to `OpenAiNativeBackend`. Anthropic requests are translated to OpenAI Chat Completions; responses are translated back to Anthropic SSE.

```
Claude Code (Anthropic Messages API)
        │  POST /v1/messages
        ▼
┌──────────────────────────────────────────┐
│  Switchyard passthrough (auto port)    │
│                                          │
│  AnthropicMessagesEndpoint   │  ← wraps body in ChatRequest.anthropic
│         │                                │
│         ▼                                │
│  RequestProcessor: model rewrite         │  ← sets body["model"] = --model
│         │                                │
│         ▼                                │
│  [native]                  [translation] │
│  AnthropicNativeBackend    OpenAiNativeBackend
│  direct /v1/messages call  translate to  │
│                            /v1/chat/completions
│         │                                │
│         ▼                                │
│  TranslationEngine                       │  ← passthrough (native) or
│                                          │    Rust codec translation
└──────────────────────────────────────────┘
        │
        ▼  POST /v1/messages  or  POST /v1/chat/completions
  NVIDIA Inference Hub
```

The `launch claude` command:
1. Starts a FastAPI server on a free local port (configurable via `--port`) with `POST /v1/messages` (Anthropic), `POST /v1/chat/completions` (OpenAI), and `POST /v1/responses` endpoints.
2. Probes `{--base-url}/v1/messages` to pick the native or translation chain (see above). Probe failure (network error, 5xx, 401) falls back to translation with a warning.
3. Wires a chain of `ModelRewriteRequestProcessor` → (`AnthropicNativeBackend` or `OpenAiNativeBackend`) → `TranslationEngine`, so every request — regardless of the model name Claude Code sends — is forwarded to `--base-url` with `--model` in the body.
4. Spawns `claude` with these env vars injected:
   - `ANTHROPIC_BASE_URL=http://127.0.0.1:<port>` — routes traffic to our proxy.
   - `ANTHROPIC_AUTH_TOKEN=switchyard` — tells Claude Code auth is handled externally, skipping the Console / Bedrock / Vertex setup wizard.
   - `ANTHROPIC_API_KEY=""` — suppresses the "auth conflict" warning.
   - `ANTHROPIC_MODEL=<--model>` + `ANTHROPIC_SMALL_FAST_MODEL=<--model>` — pin Claude Code's display-layer model name so the `/model` picker shows what we actually route to. Without this, the picker shows Claude's built-in defaults (Opus / Sonnet / Haiku).

   stdin/stdout/stderr are inherited so the interactive shell works unchanged.
5. On claude exit (or Ctrl-C), tears the proxy down and exits with claude's return code.

## CLI Options (`launch claude`)

```
switchyard launch claude [OPTIONS] [-- CLAUDE_ARGS...]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` (required) | — | Backend model name (e.g. `nvidia/moonshotai/kimi-k2.5`) |
| `--base-url` | `https://inference-api.nvidia.com/v1` (or `$NVIDIA_BASE_URL` / `$OPENAI_BASE_URL`) | Backend base URL |
| `--api-key` | `$NVIDIA_API_KEY` → `$OPENAI_API_KEY` → `secrets.json` → `"dummy"` | API key forwarded to backend |
| `--port` | auto-pick free port | Force a specific local port |
| `--timeout` | SDK default | Request timeout in seconds |
| `CLAUDE_ARGS` | — | Everything after `--` is forwarded verbatim to `claude` |

## Deterministic (LLM-classifier) routing

For `switchyard launch claude` and `switchyard launch codex`, **LLM-classifier deterministic routing is the implicit default** when no `--model` and no `--routing-profiles` is given. For `switchyard launch openclaw`, the same chain is opt-in via `--deterministic`. For each request a cheap classifier LLM inspects the recent turns and routes to strong or weak based on the classifier's read of difficulty / tool-planning / scope — **content-aware, not a coin flip**. There is no `--strong-probability` knob; the actual split is a function of the traffic mix.

```bash
export NVIDIA_API_KEY="your-nvidia-key"
switchyard launch claude                    # deterministic default — zero flags
switchyard launch codex                     # deterministic default — zero flags
switchyard launch openclaw --deterministic  # still opt-in for openclaw
```

The default trio (no model flags required):

| Tier | Default model |
|---|---|
| Strong | `aws/anthropic/bedrock-claude-opus-4-7` (Inference Hub ships Opus 4.7 only on Bedrock today) |
| Weak | `nvidia/nvidia/nemotron-3-super-v3` |
| Classifier | `nvidia/deepseek-ai/deepseek-v4-flash` |
| Profile | `coding_agent` (SIMPLE+MEDIUM→weak, COMPLEX/REASONING→strong, with tool-planning escalation) |

> **Known issue (Claude Code + MCP):** AWS Bedrock caps `toolSpec.name` at 64 characters, and Claude Code's MCP bridge auto-injects names like `mcp__plugin_microsoft_docs_microsoft_learn__microsoft_code_sample_search` (72 chars) — producing `BedrockException` 400s on every tool-bearing request until a request-side tool-name rewriter lands in the chain. If you hit this in real Claude Code MCP sessions, swap to `--model azure/anthropic/claude-opus-4-6` (Azure passthrough doesn't enforce the cap) or write a routing-profile YAML with a Claude-Code-safe strong tier.

Validated on the 100-task `openthoughts-tblite@2.0` Terminal-Bench sweep at 2026-05: **88.0% classifier vs 84.9% force-strong at ~−25% cost vs all-strong**. (Benchmarks ran without MCP tools, so the Bedrock cap doesn't affect those numbers.) Current Harbor baselines should use `benchmark/run-baseline.sh` with a checked-in routing profile so the run manifest captures the exact server configuration.

Override knobs (all available on claude/codex/openclaw):

| Flag | Default | Description |
|---|---|---|
| `--deterministic` | — | (openclaw only) Opt in to the LLM-classifier chain. Mutually exclusive with `--routing-profiles`. On claude/codex this flag has been removed — passing `--model X` or `--routing-profiles FILE` is the opt-out path. |
| `--model` | `aws/anthropic/bedrock-claude-opus-4-7` | On openclaw `--deterministic`: overrides the strong tier model id. On claude/codex: **opts out of deterministic mode entirely** (passthrough to model X). |
| `--weak-model` | `nvidia/nvidia/nemotron-3-super-v3` | Override the weak tier model id. |
| `--classifier-model` | `nvidia/deepseek-ai/deepseek-v4-flash` | Override the classifier LLM. Should be cheap + fast + long-context (every inbound request burns one classifier call). |
| `--profile` | `coding_agent` | Classifier profile (`general` / `coding_agent` / `openclaw`). Each profile bundles a system prompt + JSON schema + tier mapping. |
| `--classifier-min-confidence` | `0.0` | Below this floor the tier selector falls back to strong ("fail safer, not cheaper"). |

The classifier itself is *not* registered as a user-selectable tier — it's the routing logic, not a destination. Claude Code's `/model` picker still surfaces the strong and weak models as direct overrides.

## Advanced: signal-driven cascade

For Claude Code in particular, [cascade routing](cascade_routing.md) tends to
beat probability-based splits: the picker reads tool-result history to decide
when the agent has moved from exploration to mechanical implementation, then
swaps to the cheap tier only for those turns. On TBLite-100 the recommended
`cascade_weak_default` config (write-heavy gate only) ties all-Opus accuracy
at 58% of the cost.

## Advanced: RouteLLM strong/weak routing

For intelligent strong/weak routing instead of pinning to a single model, use the `random_routing_recipe` with RouteLLM. It routes traffic between two models with configurable probabilities — PinchBench shows 90.0% top accuracy vs 88.7% all-strong, essentially free cost savings.

Two-terminal flow:

```bash
# Terminal A
export NVIDIA_API_KEY="your-nvidia-api-key"
switchyard random-routing --strong-model openai/aws/anthropic/bedrock-claude-opus-4-6 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 --port 4000

# Terminal B
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_API_KEY=dummy
claude "Hello!"
```

`random-routing` options:

| Flag | Default | Description |
|------|---------|-------------|
| `--api-key` | `$NVIDIA_API_KEY` | API key for NVIDIA Inference Hub |
| `--base-url` | `https://inference-api.nvidia.com/v1` | Base URL for the LLM backend |
| `--port, -p` | `4000` | Port to bind to |
| `--host` | `0.0.0.0` | Host to bind to |
| `--strong-model` | (required) | Strong model for complex queries |
| `--weak-model` | (required) | Weak model for simple queries |
| `--strong-probability` | `0.5` | Probability [0.0 - 1.0] of routing to strong model |
| `--inbound` | `anthropic` | API format (`anthropic`, `openai`, or `both`) |
| `--reload` | off | Enable auto-reload for development |

### Advanced: manually pointing Claude Code at a running proxy

`launch claude` injects the env vars for you. If you're running the proxy separately (via `recipe claude-code` or `passthrough`), wire Claude Code up yourself:

Option 1 — env vars (ollama convention, works on Claude Code v2.1+):

```bash
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_AUTH_TOKEN=switchyard         # Any non-empty string; Switchyard ignores it
export ANTHROPIC_API_KEY=""                    # Suppress the "auth conflict" warning
export ANTHROPIC_MODEL=nvidia/moonshotai/kimi-k2.5            # Display this in /model picker
export ANTHROPIC_SMALL_FAST_MODEL=nvidia/moonshotai/kimi-k2.5 # Route background tasks to the same model
claude "Your prompt here"
```

Option 2 — `~/.claude/settings.json`:

```json
{
  "apiBaseUrl": "http://localhost:4000"
}
```

Then set `ANTHROPIC_API_KEY=dummy` in your shell (Claude Code requires a key to be set, even though Switchyard handles the real backend auth).

## API Key Handling

The recipe resolves credentials in this order:

1. `--api-key` CLI flag (highest priority)
2. `NVIDIA_API_KEY` environment variable
3. `OPENAI_API_KEY` environment variable

Base URL resolution follows the same pattern: `--api-base` > `NVIDIA_BASE_URL` > `OPENAI_BASE_URL`.

If no base URL is provided, it defaults to `https://inference-api.nvidia.com/v1`.

## Customization

### Change the routing split

```bash
# 70% strong, 30% weak
switchyard random-routing --strong-probability 0.7 \
  --strong-model openai/aws/anthropic/bedrock-claude-opus-4-6 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3

# All strong (no cost savings, full quality)
switchyard random-routing --strong-probability 1.0 \
  --strong-model openai/aws/anthropic/bedrock-claude-opus-4-6 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3

# All weak (maximum cost savings)
switchyard random-routing --strong-probability 0.0 \
  --strong-model openai/aws/anthropic/bedrock-claude-opus-4-6 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3
```

### Use different models

```bash
switchyard random-routing \
  --strong-model openai/openai/gpt-5.2 \
  --weak-model openai/nvidia/nvidia/llama-3.3-nemotron-super-49b-v1.5
```

### Enable OpenAI endpoint too

```bash
# Expose both /v1/messages (Anthropic) and /v1/chat/completions (OpenAI)
switchyard random-routing --inbound both \
  --strong-model openai/aws/anthropic/bedrock-claude-opus-4-6 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3
```

## Troubleshooting

**`claude` binary not found**: `launch claude` exits with code 127 if it can't find `claude` on `$PATH` or at `~/.claude/local/claude` / `~/.local/bin/claude`. Install with `curl -fsSL https://claude.ai/install.sh | bash`.

**Connection refused** (advanced flow): Ensure the proxy is running on the expected port. Check with `curl http://localhost:4000/health`. With `launch claude` the proxy picks a free port — see the `Proxy ready on http://127.0.0.1:<port>` log line.

**API key errors**: Verify `NVIDIA_API_KEY` is set and valid. Check the proxy logs for credential warnings.

**Model not found**: The model names must match what NVIDIA Inference Hub exposes. Check available models at `GET /v1/models` on the hub.

**Claude Code ignores ANTHROPIC_BASE_URL** (advanced flow): Make sure the env var is exported in the same shell session where you run `claude`. Alternatively, use `~/.claude/settings.json`. `launch claude` handles this for you.

**Claude's `/model` command shows Anthropic defaults instead of my model**: `launch claude` sets `ANTHROPIC_MODEL` + `ANTHROPIC_SMALL_FAST_MODEL` in the subprocess env so the picker shows your `--model`. If you still see `Opus` / `Sonnet` / `Haiku` only, you're on an older Claude Code build — upgrade to v2.1.116+.
