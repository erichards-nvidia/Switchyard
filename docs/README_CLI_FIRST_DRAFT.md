# Nemo Switchyard

Switchyard runs a local proxy between coding agents and LLM backends. Use it to
route Claude Code, Codex, OpenAI clients, and Anthropic clients through one
backend surface with protocol translation, routing, and usage stats.

The common path is:

```text
Claude Code / Codex / OpenAI client
        -> local Switchyard proxy
        -> NVIDIA Inference Hub, OpenAI-compatible endpoint, or local model server
```

## Quick Start

Install Switchyard:

```bash
python -m pip install --upgrade pip
pip install nemo-switchyard \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

Set credentials:

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"
```

Configure launch defaults:

```bash
nemo-switchyard configure
```

Verify the backend and proxy path:

```bash
nemo-switchyard verify proxy --model nvidia/moonshotai/kimi-k2.6
```

Expected success signal:

```text
verify proxy: PASS (model=nvidia/moonshotai/kimi-k2.6, ...)
```

Launch a coding agent:

```bash
# Claude Code
nemo-switchyard launch claude

# Codex
nemo-switchyard launch codex
```

Switchyard starts a local proxy on an available port, points the coding agent at
that proxy, and shuts the proxy down when the agent exits.

## What To Use

| Task | Command |
|------|---------|
| Configure provider, credentials, and launch defaults | `nemo-switchyard configure` |
| Show saved defaults, key source, and harness binaries | `nemo-switchyard status` |
| Verify backend and proxy only | `nemo-switchyard verify proxy` |
| Verify Claude Code end-to-end | `nemo-switchyard verify claude` |
| Verify Codex end-to-end | `nemo-switchyard verify codex` |
| Launch Claude Code through Switchyard | `nemo-switchyard launch claude` |
| Launch Codex through Switchyard | `nemo-switchyard launch codex` |
| Run a standalone OpenAI/Anthropic/Responses proxy | `nemo-switchyard passthrough` |
| Run weighted strong/weak routing | `nemo-switchyard random-routing` |

## Launch Claude Code

Use the saved defaults:

```bash
nemo-switchyard launch claude
```

Override the model for one session:

```bash
nemo-switchyard launch claude \
  --model aws/anthropic/bedrock-claude-opus-4-7
```

Use a built-in random-routing preset:

```bash
nemo-switchyard launch claude \
  --preset opus_kimi \
  --strong-probability 0.5
```

Forward arguments to Claude Code after `--`:

```bash
nemo-switchyard launch claude -- --version
```

## Launch Codex

Use the saved defaults:

```bash
nemo-switchyard launch codex
```

Override the model for one session:

```bash
nemo-switchyard launch codex --model nvidia/moonshotai/kimi-k2.6
```

Forward arguments to Codex after `--`:

```bash
nemo-switchyard launch codex -- --version
nemo-switchyard launch codex -- exec "say hello"
```

The Codex launcher injects a temporary provider configuration for the child
process. It does not edit `~/.codex/config.toml`.

## Verify The Setup

Use `verify` before a first launch, after changing credentials, or in CI. It
prints a checklist and exits non-zero on failure.

Backend and proxy only:

```bash
nemo-switchyard verify proxy --model nvidia/moonshotai/kimi-k2.6
```

Claude Code end-to-end:

```bash
nemo-switchyard verify claude --model aws/anthropic/bedrock-claude-opus-4-7
```

Codex end-to-end:

```bash
nemo-switchyard verify codex --model nvidia/moonshotai/kimi-k2.6
```

Typical success output:

```text
[1/6] Resolve credentials...
        OK (api_key=***** from $NVIDIA_API_KEY, base_url=https://inference-api.nvidia.com/v1, ...)
...
verify proxy: PASS (model=nvidia/moonshotai/kimi-k2.6, ...)
```

If verification fails, fix the first failing checklist row before debugging
later rows. Common causes are:

| Failure | What to check |
|---------|---------------|
| No API key resolved | Set `NVIDIA_API_KEY`, pass `--api-key`, or rerun `nemo-switchyard configure` |
| Backend returns 401 | The resolved key is invalid or lacks access to the selected backend |
| Backend returns 404 for `/models` | The `--base-url` should usually end in `/v1` |
| Claude/Codex binary not found | Install the harness or put it on `PATH` |

## Confirm Traffic Is Routed

When `launch claude` starts, it prints a status line like:

```text
switchyard -> nvidia/moonshotai/kimi-k2.6 (proxy :57303)  [debug log: ...]
```

For non-TTY launches, the ready banner includes the stats URL:

```text
switchyard ready -> nvidia/moonshotai/kimi-k2.6
  proxy:  http://127.0.0.1:57303
  stats:  curl -s http://127.0.0.1:57303/v1/routing/stats | python3 -m json.tool
```

During a Claude Code session, the footer shows request and token totals. You can
also query the stats endpoint directly:

```bash
curl -s http://127.0.0.1:<port>/v1/routing/stats | python3 -m json.tool
```

The response includes:

```json
{
  "total_requests": 3,
  "total_tokens": {
    "prompt": 1200,
    "completion": 240,
    "total": 1440
  },
  "models": {
    "nvidia/moonshotai/kimi-k2.6": {
      "tier": "",
      "calls": 3,
      "total_tokens": 1440
    }
  }
}
```

For random routing, `models` contains the selected strong and weak models, and
each model has a `tier` such as `strong` or `weak`.

## Use A Local Endpoint

Switchyard can point at any OpenAI-compatible `/v1` endpoint, including local
vLLM, SGLang, or an internal gateway.

Verify the local endpoint:

```bash
nemo-switchyard verify proxy \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key dummy \
  --model <served-model-id>
```

Launch Claude Code through it:

```bash
nemo-switchyard launch claude \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key dummy \
  --model <served-model-id>
```

Launch Codex through it:

```bash
nemo-switchyard launch codex \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key dummy \
  --model <served-model-id>
```

## Use Random Routing

Random routing sends each request to either a strong or weak model with a
weighted coin flip. This is useful for lowering cost while keeping a strong
model available for a controlled fraction of traffic.

Use a preset:

```bash
nemo-switchyard launch claude \
  --preset opus_kimi \
  --strong-probability 0.5
```

Run a standalone random-routing proxy:

```bash
nemo-switchyard random-routing \
  --preset opus_nemotron_super \
  --strong-probability 0.5 \
  --port 4000
```

Manual strong/weak models:

```bash
nemo-switchyard random-routing \
  --strong-model openai/openai/openai/gpt-5.2 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
  --strong-probability 0.5 \
  --port 4000
```

Common presets:

| Preset | Strong | Weak |
|--------|--------|------|
| `opus_nemotron_super` | Claude Opus 4.6 | Nemotron-3 Super v3 |
| `gpt5_nemotron_super` | GPT-5.2 | Nemotron-3 Super v3 |
| `opus_kimi` | Claude Opus 4.6 on Azure | Moonshot Kimi K2.6 |
| `opus_minimax` | Claude Opus 4.6 | MiniMax M2.7 |
| `opus_47_nemotron_super` | Claude Opus 4.7 | Nemotron-3 Super v3 |
| `opus_47_kimi` | Claude Opus 4.7 | Moonshot Kimi K2.6 |
| `opus_47_minimax` | Claude Opus 4.7 | MiniMax M2.7 |

For Claude Code with MCP servers attached, prefer `opus_kimi`; the Azure-hosted
Opus route avoids Bedrock's 64-character tool-name limit.

## Run A Standalone Proxy

Use `passthrough` when another process needs a stable HTTP endpoint.

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"

nemo-switchyard passthrough \
  --port 4000 \
  --base-url https://inference-api.nvidia.com/v1 \
  --api-key "$NVIDIA_API_KEY"
```

The V2 proxy serves all three inbound formats:

| Client format | Endpoint |
|---------------|----------|
| OpenAI Chat Completions | `POST /v1/chat/completions` |
| OpenAI Responses | `POST /v1/responses` |
| Anthropic Messages | `POST /v1/messages` |

Point a client at the proxy:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:4000/v1
export OPENAI_API_KEY=dummy
```

Claude Code can use the same proxy:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:4000
export ANTHROPIC_AUTH_TOKEN=switchyard
export ANTHROPIC_API_KEY=""
claude
```

## Configuration

Show saved settings:

```bash
nemo-switchyard status
```

Check backend model discovery:

```bash
nemo-switchyard status --check
```

Reset saved config and credentials:

```bash
nemo-switchyard configure --reset
```

Useful configure flags:

| Flag | Purpose |
|------|---------|
| `--target claude` | Configure only Claude Code defaults |
| `--target codex` | Configure only Codex defaults |
| `--no-model-discovery` | Skip `GET /models` and keep explicit/saved model IDs |
| `--no-tui` | Use plain text prompts instead of the interactive picker |

Credential and base URL priority:

| Setting | Priority |
|---------|----------|
| API key | `--api-key`, then `NVIDIA_API_KEY`, then `OPENAI_API_KEY`, then saved credentials |
| Base URL | `--base-url`, then `NVIDIA_BASE_URL`, then `OPENAI_BASE_URL`, then saved config, then built-in default |

Saved files:

| File | Contents |
|------|----------|
| `~/.config/nemo-switchyard/config.json` | Non-secret provider and launch defaults |
| `~/.config/nemo-switchyard/credentials.json` | API keys with owner-only permissions |

## How It Works

Switchyard separates client protocol, routing logic, backend calls, and response
translation.

```text
RequestProcessor* -> LLMBackend -> ResponseProcessor* -> ResponseTranslator
```

For the CLI launchers:

1. Switchyard builds a V2 chain for the selected model or routing preset.
2. It starts a local FastAPI proxy on `127.0.0.1`.
3. It points Claude Code or Codex at that proxy for the child process only.
4. It rewrites the request model to the configured backend model.
5. It translates formats when needed.
6. It records usage stats and shuts the proxy down when the child exits.

Claude Code speaks Anthropic Messages. Codex speaks OpenAI Responses. Most
OpenAI-compatible backends speak Chat Completions. Switchyard handles those
format boundaries for the user.

## Python SDK

Most users should start with the CLI. Use the SDK when embedding Switchyard
inside another Python service.

V2 is the supported direction for new integrations:

```python
from nemo_switchyard import SwitchyardV2Recipes, build_switchyard_v2_app
import uvicorn

switchyard = SwitchyardV2Recipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)

uvicorn.run(build_switchyard_v2_app(switchyard), port=4000)
```

For custom behavior, compose V2 roles directly:

```python
from nemo_switchyard import (
    DefaultResponseTranslator,
    OpenAILLMBackend,
    SwitchyardV2,
)
from nemo_switchyard.core.llm_client import OpenAILLMClient

switchyard = SwitchyardV2(
    backend=OpenAILLMBackend(
        OpenAILLMClient(
            api_key="sk-...",
            base_url="https://api.openai.com/v1",
        )
    ),
    translator=DefaultResponseTranslator(),
)
```

Legacy V1 strategy APIs still exist for compatibility, but new work should use
V2.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `verify` cannot resolve an API key | Export `NVIDIA_API_KEY`, pass `--api-key`, or rerun `nemo-switchyard configure` |
| `GET /models` returns 401 | Check that the selected key has access to the backend |
| `GET /models` returns 404 | Check that `--base-url` ends in `/v1` |
| Claude Code cannot find `claude` | Install Claude Code and ensure it is on `PATH` |
| Codex cannot find `codex` | Install Codex and ensure it is on `PATH` |
| Random routing stats show one model only | Send more requests or adjust `--strong-probability` |
| Claude Code with MCP fails on Bedrock tool names | Use `--preset opus_kimi` |

## More Documentation

- [Claude Code Routing](claude_code_routing.md)
- [V2 Architecture](V2_REFACTOR.md)
- [Strong Types](STRONG_TYPES.md)
- [Random Routing Design](random_routing_v2_design.md)
- [Latency Service Routing](latency_service_routing_design.md)
- [Harness and Model Compatibility](HARNESS_MODEL_COMPATIBILITY.md)

## License

MIT
