# Claude Code Routing with Switchyard

Route Claude Code traffic through Switchyard for cost-optimized routing between strong and weak models via NVIDIA Inference Hub.

## Installation

The package is published to NVIDIA's company-wide Artifactory (`nv-shared` PyPI) and the project's GitLab PyPI registry.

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

```bash
# 1. Start the proxy
export NVIDIA_API_KEY="your-nvidia-api-key"
nemo-switchyard recipe claude-code

# 2. In another terminal, point Claude Code at the proxy
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_API_KEY=dummy
claude "Hello!"
```

## How It Works

```
Claude Code (Anthropic Messages API)
        │
        ▼
┌─────────────────────────────┐
│  Switchyard Proxy :4000     │
│                             │
│  AnthropicMessagesEndpoint  │  ← Translates Anthropic ↔ OpenAI format
│         │                   │
│         ▼                   │
│  RouteLLM (random 50/50)   │  ← Routes between strong/weak models
│       ╱     ╲               │
│      ▼       ▼              │
│   Strong    Weak            │
│   (Opus)   (Nemotron)       │
└─────────────────────────────┘
        │
        ▼
  NVIDIA Inference Hub
```

The `recipe claude-code` command:
1. Starts a FastAPI server on port 4000 with an Anthropic Messages API endpoint (`POST /v1/messages`)
2. Configures RouteLLM with `router_type=random` and `threshold=0.5` for a 50/50 split
3. Routes to strong model (e.g., Claude Opus 4.6) or weak model (e.g., Nemotron-3-super) via NVIDIA Inference Hub

PinchBench shows 50/50 random routing achieves **90.0% top accuracy** vs 88.7% all-strong — quality indistinguishable from direct Opus 4.6.

## CLI Options

```
nemo-switchyard recipe claude-code [OPTIONS]
```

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

## Connecting Claude Code

### Option 1: Environment Variables

```bash
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_API_KEY=dummy   # Any non-empty string; Switchyard handles real auth
claude "Your prompt here"
```

### Option 2: Claude Code Settings

Add to `~/.claude/settings.json`:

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
nemo-switchyard recipe claude-code --threshold 0.3

# All strong (no cost savings, full quality)
nemo-switchyard recipe claude-code --threshold 0.0

# All weak (maximum cost savings)
nemo-switchyard recipe claude-code --threshold 1.0
```

### Use different models

```bash
nemo-switchyard recipe claude-code \
  --strong-model openai/openai/gpt-5.2 \
  --weak-model openai/nvidia/nvidia/llama-3.3-nemotron-super-49b-v1.5
```

### Enable OpenAI endpoint too

```bash
# Expose both /v1/messages (Anthropic) and /v1/chat/completions (OpenAI)
nemo-switchyard recipe claude-code --inbound both
```

### Use the RouteLLM subcommand for advanced routing

For BERT-based intelligent routing (instead of random), use the `routellm` subcommand directly:

```bash
nemo-switchyard routellm \
  --inbound anthropic \
  --router-type bert \
  --threshold 0.6 \
  --strong-model openai/aws/anthropic/bedrock-claude-opus-4-6 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
  --api-key $NVIDIA_API_KEY
```

## Troubleshooting

**Connection refused**: Ensure the proxy is running on the expected port. Check with `curl http://localhost:4000/health`.

**API key errors**: Verify `NVIDIA_API_KEY` is set and valid. Check the proxy logs for credential warnings.

**Model not found**: The model names must match what NVIDIA Inference Hub exposes. Check available models at `GET /v1/models` on the hub.

**Claude Code ignores ANTHROPIC_BASE_URL**: Make sure the env var is exported in the same shell session where you run `claude`. Alternatively, use `~/.claude/settings.json`.
