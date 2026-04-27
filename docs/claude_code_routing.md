# Claude Code Routing with Switchyard

Route Claude Code traffic through Switchyard for cost-optimized routing between strong and weak models via NVIDIA Inference Hub.

## Installation

The package is published to NVIDIA's company-wide Artifactory (`nv-shared` PyPI) and the project's GitLab PyPI registry.

### Default install is slim

The default install is ~64 MB and covers the V2 hot paths: `launch claude` (including `--preset opus_kimi` and friends — V2 random-routing is a from-scratch lightweight reimplementation, doesn't need RouteLLM), `passthrough`, and the V1 pure-passthrough compat wrappers. **No torch, no transformers, no huggingface, no routellm, no openai-agents** — those live in optional extras and only get pulled in when you explicitly opt in.

| What you want to run | Install command |
|---|---|
| `nemo-switchyard launch claude` (incl. all `--preset` options), `passthrough` | `pip install nemo-switchyard` |
| V1 RouteLLM strong/weak routing (`recipe claude-code`, `routellm` subcommand) | `pip install 'nemo-switchyard[gpu]'` |
| V1 OpenAI Agents-SDK orchestrator (deprecated) | `pip install 'nemo-switchyard[agents]'` |
| Both V1 heavy paths at once | `pip install 'nemo-switchyard[v1]'` |
| V2 LangGraph orchestrator | `pip install 'nemo-switchyard[langgraph]'` |
| Benchmarks (harbor, swe-bench, …) | `pip install 'nemo-switchyard[benchmark]'` |
| Everything | `pip install 'nemo-switchyard[v1,langgraph,benchmark]'` |

Extras compose — combine any of the above in one command with commas.

> **Requires pip ≥ 25.** Older pip (24.x) has a known bug parsing this project's `METADATA` (`InvalidVersion: 'gpu'`). If install fails with that error, run `pip install --upgrade pip` and retry.

### Option A: Install from nv-shared Artifactory (recommended)

```bash
pip install nemo-switchyard \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

Or, if you'd prefer to skip the `--extra-index-url` flag every time, configure it once:

#### Persist nv-shared in pip config (optional)

Add the NVIDIA Artifactory index to your pip config:

**macOS / Linux**: `~/.config/pip/pip.conf` (or `~/.pip/pip.conf`)

```ini
[global]
extra-index-url = https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

If your Artifactory instance requires authentication, use your NVIDIA SSO credentials:

```ini
[global]
extra-index-url = https://<NVIDIA_USERNAME>:<ARTIFACTORY_API_KEY>@urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

You can generate an Artifactory API key at https://urm.nvidia.com/ui/admin/artifactory/user_profile.

Then install with:

```bash
pip install nemo-switchyard
```

### Option B: Install from GitLab PyPI

```bash
pip install nemo-switchyard \
  --index-url https://gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi/simple \
  --extra-index-url https://pypi.org/simple
```

You will be prompted for credentials. Use your GitLab username and a [personal access token](https://gitlab-master.nvidia.com/-/user_settings/personal_access_tokens) with `read_api` scope.

To persist credentials, add to `~/.config/pip/pip.conf`:

```ini
[global]
extra-index-url = https://__token__:<YOUR_PERSONAL_ACCESS_TOKEN>@gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi/simple
```

### Option C: Install from source

```bash
git clone https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard.git
cd nemo-switchyard
pip install .
```

## Quick Start

One command, one terminal:

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"
nemo-switchyard launch claude --model nvidia/moonshotai/kimi-k2.5
```

Switchyard starts a V2 passthrough proxy on an auto-picked free local port, spawns `claude` against it with the right env vars preset, and drops you straight into the Claude Code interactive shell. Exit claude → proxy shuts down automatically.

Swap `--model` for any model NVIDIA Inference Hub exposes, e.g. `aws/anthropic/bedrock-claude-opus-4-7`.

## How It Works

At startup, `launch claude` probes `{--base-url}/v1/messages` once to decide how to route traffic:

- **Native mode** (backend accepts `/v1/messages` — e.g. `aws/anthropic/*`, `azure/anthropic/*` on Inference Hub): the chain uses `AnthropicNativeLLMBackend`. Anthropic-shaped requests from Claude Code go through with zero translation, full fidelity for Anthropic-native features (prompt caching, extended thinking, `context_management`, `container`, etc.).
- **Translation mode** (OpenAI-only backends — e.g. `nvidia/moonshotai/kimi-k2.5`): the chain falls back to `OpenAILLMBackend`. Anthropic requests are translated to OpenAI Chat Completions; responses are translated back to Anthropic SSE.

```
Claude Code (Anthropic Messages API)
        │  POST /v1/messages
        ▼
┌──────────────────────────────────────────┐
│  SwitchyardV2 passthrough (auto port)    │
│                                          │
│  SwitchyardV2AnthropicMessagesEndpoint   │  ← wraps body in AnthropicChatRequest
│         │                                │
│         ▼                                │
│  RequestProcessor: model rewrite         │  ← sets body["model"] = --model
│         │                                │
│         ▼                                │
│  [native]                  [translation] │
│  AnthropicNativeLLMBackend OpenAILLMBackend
│  direct /v1/messages call  translate to  │
│                            /v1/chat/completions
│         │                                │
│         ▼                                │
│  DefaultResponseTranslator               │  ← passthrough (native) or
│                                          │    ChatResponseTranslationEngine (translation)
└──────────────────────────────────────────┘
        │
        ▼  POST /v1/messages  or  POST /v1/chat/completions
  NVIDIA Inference Hub
```

The `launch claude` command:
1. Starts a FastAPI server on a free local port (configurable via `--port`) with `POST /v1/messages` (Anthropic), `POST /v1/chat/completions` (OpenAI), and `POST /v1/responses` endpoints.
2. Probes `{--base-url}/v1/messages` to pick the native or translation chain (see above). Probe failure (network error, 5xx, 401) falls back to translation with a warning.
3. Wires a chain of `ModelRewriteRequestProcessor` → (`AnthropicNativeLLMBackend` or `OpenAILLMBackend`) → `DefaultResponseTranslator`, so every request — regardless of the model name Claude Code sends — is forwarded to `--base-url` with `--model` in the body.
4. Spawns `claude` with these env vars injected:
   - `ANTHROPIC_BASE_URL=http://127.0.0.1:<port>` — routes traffic to our proxy.
   - `ANTHROPIC_AUTH_TOKEN=switchyard` — tells Claude Code auth is handled externally, skipping the Console / Bedrock / Vertex setup wizard.
   - `ANTHROPIC_API_KEY=""` — suppresses the "auth conflict" warning.
   - `ANTHROPIC_MODEL=<--model>` + `ANTHROPIC_SMALL_FAST_MODEL=<--model>` — pin Claude Code's display-layer model name so the `/model` picker shows what we actually route to. Without this, the picker shows Claude's built-in defaults (Opus / Sonnet / Haiku).

   stdin/stdout/stderr are inherited so the interactive shell works unchanged.
5. On claude exit (or Ctrl-C), tears the proxy down and exits with claude's return code.

## CLI Options (`launch claude`)

```
nemo-switchyard launch claude [OPTIONS] [-- CLAUDE_ARGS...]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` (required) | — | Backend model name (e.g. `nvidia/moonshotai/kimi-k2.5`) |
| `--base-url` | `https://inference-api.nvidia.com/v1` (or `$NVIDIA_BASE_URL` / `$OPENAI_BASE_URL`) | Backend base URL |
| `--api-key` | `$NVIDIA_API_KEY` → `$OPENAI_API_KEY` → `secrets.json` → `"dummy"` | API key forwarded to backend |
| `--port` | auto-pick free port | Force a specific local port |
| `--timeout` | SDK default | Request timeout in seconds |
| `CLAUDE_ARGS` | — | Everything after `--` is forwarded verbatim to `claude` |

## Advanced: RouteLLM strong/weak routing

If you want intelligent strong/weak routing instead of pinning to a single model, use the V1 `recipe claude-code` subcommand. It runs RouteLLM across two models (default: Claude Opus 4.6 + Nemotron-3-super) with a random 50/50 split — PinchBench shows 90.0% top accuracy vs 88.7% all-strong, essentially free cost savings.

Two-terminal flow:

```bash
# Terminal A
export NVIDIA_API_KEY="your-nvidia-api-key"
nemo-switchyard-v1 recipe claude-code

# Terminal B
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_API_KEY=dummy
claude "Hello!"
```

`recipe claude-code` options:

| Flag | Default | Description |
|------|---------|-------------|
| `--api-key` | `$NVIDIA_API_KEY` | API key for NVIDIA Inference Hub |
| `--api-base` | `https://inference-api.nvidia.com/v1` | Base URL for the LLM backend |
| `--port, -p` | `4000` | Port to bind to |
| `--host` | `0.0.0.0` | Host to bind to |
| `--strong-model` | `openai/aws/anthropic/bedrock-claude-opus-4-6` | Strong model for complex queries |
| `--weak-model` | `openai/nvidia/nvidia/nemotron-3-super-v3` | Weak model for simple queries |
| `--threshold` | `0.5` | Routing threshold (0.0 = all strong, 1.0 = all weak) |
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
nemo-switchyard-v1 recipe claude-code --threshold 0.3

# All strong (no cost savings, full quality)
nemo-switchyard-v1 recipe claude-code --threshold 0.0

# All weak (maximum cost savings)
nemo-switchyard-v1 recipe claude-code --threshold 1.0
```

### Use different models

```bash
nemo-switchyard-v1 recipe claude-code \
  --strong-model openai/openai/gpt-5.2 \
  --weak-model openai/nvidia/nvidia/llama-3.3-nemotron-super-49b-v1.5
```

### Enable OpenAI endpoint too

```bash
# Expose both /v1/messages (Anthropic) and /v1/chat/completions (OpenAI)
nemo-switchyard-v1 recipe claude-code --inbound both
```

### Use the RouteLLM subcommand for advanced routing

For BERT-based intelligent routing (instead of random), use the `routellm` subcommand directly:

```bash
nemo-switchyard-v1 routellm \
  --inbound anthropic \
  --router-type bert \
  --threshold 0.6 \
  --strong-model openai/aws/anthropic/bedrock-claude-opus-4-6 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
  --api-key $NVIDIA_API_KEY
```

## Troubleshooting

**`claude` binary not found**: `launch claude` exits with code 127 if it can't find `claude` on `$PATH` or at `~/.claude/local/claude` / `~/.local/bin/claude`. Install with `curl -fsSL https://claude.ai/install.sh | bash`.

**Connection refused** (advanced flow): Ensure the proxy is running on the expected port. Check with `curl http://localhost:4000/health`. With `launch claude` the proxy picks a free port — see the `Proxy ready on http://127.0.0.1:<port>` log line.

**API key errors**: Verify `NVIDIA_API_KEY` is set and valid. Check the proxy logs for credential warnings.

**Model not found**: The model names must match what NVIDIA Inference Hub exposes. Check available models at `GET /v1/models` on the hub.

**Claude Code ignores ANTHROPIC_BASE_URL** (advanced flow): Make sure the env var is exported in the same shell session where you run `claude`. Alternatively, use `~/.claude/settings.json`. `launch claude` handles this for you.

**Claude's `/model` command shows Anthropic defaults instead of my model**: `launch claude` sets `ANTHROPIC_MODEL` + `ANTHROPIC_SMALL_FAST_MODEL` in the subprocess env so the picker shows your `--model`. If you still see `Opus` / `Sonnet` / `Haiku` only, you're on an older Claude Code build — upgrade to v2.1.116+.
