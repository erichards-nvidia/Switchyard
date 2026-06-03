# Getting Started with Switchyard

This guide walks you through setting up Switchyard and running your first request in under 10 minutes.

## Prerequisites

- Python 3.12 or later
- macOS or Linux
- An API key for your chosen backend (OpenAI, Anthropic, etc.)

## Step 1: Install

```bash
pip install switchyard
```

## Step 2: Set your API key

Choose one of these:

```bash
# Option A: Environment variable
export OPENAI_API_KEY="sk-..."

# Option B: Secrets file (optional, for convenience)
mkdir -p secrets/
cat > secrets/secrets.json <<EOF
{
  "openai": {
    "api_key": "sk-..."
  }
}
EOF
```

## Telemetry header and opt-out

Switchyard adds a lightweight `X-Switchyard-Version` header to outbound LLM SDK calls. The header contains the installed `switchyard` package version so upstream request logs can attribute traffic to a Switchyard release. No request or response content is added by this telemetry helper.

To disable the header, set:

```bash
export SWITCHYARD_TELEMETRY_OPT_OUT=1
```

For compatibility with older environments, `NEMO_SWITCHYARD_TELEMETRY_OPT_OUT=1` is also honored.

## Step 3: Start a proxy server

Create a minimal routing-profile YAML file, then start the server:

```bash
cat > routes.yaml <<'EOF'
defaults:
  api_key: ${OPENAI_API_KEY}
  base_url: https://api.openai.com/v1
  format: openai

routes:
  gpt-4o:
    type: model
    target: gpt-4o
EOF

# Start proxy on port 4000
switchyard serve --routing-profiles routes.yaml --port 4000
```

You should see:

```
INFO:     Uvicorn running on http://0.0.0.0:4000 (Press CTRL+C to quit)
```

## Step 4: Make your first request

In another terminal, test the proxy with `curl`:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "What is 2+2?"}]
  }'
```

You should get back a JSON response with the LLM's answer.

## Step 5: Use with Claude Code

Switchyard shines when integrated with Claude Code:

```bash
switchyard launch claude --base-url https://api.openai.com/v1
```

This:
1. Starts a local Switchyard proxy on an auto-picked free port
2. Injects the right env vars into Claude Code
3. Drops you into the Claude Code interactive shell
4. Shuts down the proxy when you exit

No manual proxy management needed!

### LLM-as-classifier routing for coding agents

For content-aware strong/weak routing, declare a `type: deterministic` route in your YAML and pass it via `--routing-profiles`:

```yaml
# routes.yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  smart:
    type: deterministic
    profile: coding_agent
    fallback_target_on_evict: strong
    classifier:
      model: nvidia/deepseek-ai/deepseek-v4-flash
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
      min_confidence: 0.0
      fail_open: true
    strong:
      id: strong
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      id: weak
      model: nvidia/nvidia/nemotron-3-super-v3
```

```bash
switchyard launch claude --routing-profiles routes.yaml
```

See [CLI Reference → LLM-as-classifier routing](CLI_REFERENCE.md#llm-as-classifier-routing-launchers-only) for profile options and classifier tuning.

## Common Patterns

### Random Routing Between Models

Route 50/50 between two models using a routing-profile YAML:

```yaml
# routes.yaml
defaults:
  api_key: ${OPENAI_API_KEY}
  base_url: https://api.openai.com/v1
  format: openai

routes:
  ab-split:
    type: random_routing
    fallback_target_on_evict: strong
    strong:
      id: strong
      model: gpt-4o
    weak:
      id: weak
      model: gpt-4o-mini
    strong_probability: 0.5
```

```bash
switchyard serve --routing-profiles routes.yaml --port 4000
```

### Cascade Routing (signal-driven escalation)

Cascade picks the weak or strong tier per request from tool-result-history
signals — the strong tier handles exploration and error recovery, the weak
tier handles mechanical implementation. An optional LLM classifier breaks
ties when the signal scorer is unsure:

```yaml
# routes.yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  cascade:
    type: cascade
    picker: cascade_strong_default     # or cascade_weak_default
    confidence_threshold: 0.7
    fallback_target_on_evict: strong   # target id used when picked target is evicted
    strong:
      id: strong
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      id: weak
      model: nvidia/nvidia/nemotron-3-super-v3
    classifier:                        # optional — omit to use signals only
      model: nvidia/deepseek-ai/deepseek-v4-flash
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
```

```bash
switchyard serve --routing-profiles routes.yaml --port 4000
```

See [Cascade Routing](cascade_routing.md) for the picker layers, signal
dimensions, calibration data, and the `GET /v1/cascade/decisions` endpoint.

### Plan-Execute (strong planner + weak executor)

A strong planner decomposes each turn (cadence 2 by default) and the plan is
prefilled so a cheap executor continues from it. Declare a `type: plan_execute`
route and serve it directly or via a launcher:

```yaml
# routes.yaml
routes:
  plan-execute:
    type: plan_execute
    cadence_n: 2                 # plan every N assistant turns
    planner:
      model: azure/anthropic/claude-opus-4-6
      api_key: ${OPENAI_API_KEY}
      base_url: https://api.openai.com/v1
    executor:
      model: nvidia/nvidia/nemotron-3-super-v3
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
```

```bash
switchyard launch codex --routing-profiles routes.yaml
```

Omit `planner`/`executor` to fall back to the shipping preset (planner
`azure/anthropic/claude-opus-4-6`, executor `nvidia/nvidia/nemotron-3-super-v3`,
cadence 2). See [CLI Reference → Plan-execute](CLI_REFERENCE.md#plan-execute-type-plan_execute-route).

### Use as a Python Library

```python
import asyncio

from switchyard import ChatRequest, SwitchyardRecipes

switchyard = SwitchyardRecipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)

async def chat(user_message: str) -> str:
    request = ChatRequest.openai_chat({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": user_message}],
    })
    response = await switchyard.call(request)
    # response is a JSON-compatible dict matching the OpenAI Chat Completions shape.
    return response.get("choices", [{}])[0].get("message", {}).get("content", "")

result = asyncio.run(chat("What is the capital of France?"))
print(result)
```

## Troubleshooting

### "API key not found"

Ensure your API key is set:

```bash
echo $OPENAI_API_KEY  # Should print your key
```

Or pass the key via the `--api-key` flag to `switchyard serve`:

```bash
switchyard serve --routing-profiles routes.yaml --api-key sk-... --port 4000
```

### "Connection refused"

- Is the proxy running? Check `curl http://localhost:4000/health`
- Wrong port? Use `--port 4000` (or whatever you chose)

### "Invalid model name"

The model name you send in the request must be valid for the backend. Check:

- OpenAI: [https://platform.openai.com/docs/models](https://platform.openai.com/docs/models)
- Anthropic: [https://docs.anthropic.com/claude/reference/getting-started-with-the-api](https://docs.anthropic.com/claude/reference/getting-started-with-the-api)

### Development Setup

To hack on Switchyard itself:

```bash
git clone https://github.com/NVIDIA-dev/switchyard.git
cd switchyard
uv sync
source .venv/bin/activate

# Run tests
uv run pytest tests/ -v

# Run linting and type checks
uv run ruff check .
uv run mypy switchyard
```

See [CONTRIBUTING.md](https://github.com/NVIDIA-dev/switchyard/blob/main/CONTRIBUTING.md) and [DEVELOPMENT.md](https://github.com/NVIDIA-dev/switchyard/blob/main/DEVELOPMENT.md) for more.

## Next Steps

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — understand the chain architecture
- **[README.md](https://github.com/NVIDIA-dev/switchyard/blob/main/README.md)** — explore other use cases
- **[AGENTS.md](https://github.com/NVIDIA-dev/switchyard/blob/main/AGENTS.md)** — deep dive into design philosophy
- **[GitHub Issues](https://github.com/NVIDIA-dev/switchyard/issues)** — report bugs or request features
