# Getting Started with Nemo Switchyard

This guide walks you through setting up Switchyard and running your first request in under 10 minutes.

## Prerequisites

- Python 3.10 or later
- macOS or Linux
- An API key for your chosen backend (OpenAI, Anthropic, etc.)

## Step 1: Install

```bash
pip install nemo-switchyard
```

Optional: install with RouteLLM support for intelligent cost-optimized routing:

```bash
pip install "nemo-switchyard[gpu]"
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

The simplest way to try Switchyard is to run a passthrough proxy that accepts OpenAI and/or Anthropic requests and forwards them to your backend:

```bash
# Start proxy on port 4000
nemo-switchyard passthrough --port 4000 --inbound both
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
nemo-switchyard launch claude --base-url https://api.openai.com/v1
```

This:
1. Starts a local Switchyard proxy on an auto-picked free port
2. Injects the right env vars into Claude Code
3. Drops you into the Claude Code interactive shell
4. Shuts down the proxy when you exit

No manual proxy management needed!

## Common Patterns

### Random Routing Between Models

Route 50/50 between two models:

```bash
nemo-switchyard random-routing \
  --strong-model gpt-4o \
  --weak-model gpt-4o-mini \
  --strong-probability 0.5 \
  --port 4000
```

### RouteLLM Cost-Optimized Routing

Use BERT-based routing to intelligently choose between a strong and weak model:

```bash
nemo-switchyard routellm \
  --strong-model gpt-4o \
  --weak-model gpt-4o-mini \
  --threshold 0.5 \
  --port 4000
```

(Requires `pip install "nemo-switchyard[gpu]"`)

### Use as a Python Library

```python
from nemo_switchyard import SwitchyardV2Recipes
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
import asyncio

switchyard = SwitchyardV2Recipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)

async def chat(user_message: str) -> str:
    request = OpenAIChatRequest({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": user_message}],
    })
    response = await switchyard.call(request)
    # response is a ChatResponse subclass with .body (dict) and streaming support
    return response.body.get("choices", [{}])[0].get("message", {}).get("content", "")

result = asyncio.run(chat("What is the capital of France?"))
print(result)
```

## Troubleshooting

### "API key not found"

Ensure your API key is set:

```bash
echo $OPENAI_API_KEY  # Should print your key
```

Or use the `--api-key` flag:

```bash
nemo-switchyard passthrough --api-key sk-... --port 4000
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
git clone https://github.com/NVIDIA/nemo-switchyard.git
cd nemo-switchyard
./setup.sh --dev
source .venv/bin/activate

# Run tests
pytest tests/ -v

# Run linting and type checks
uv run ruff check .
uv run mypy nemo_switchyard
```

See [CONTRIBUTING.md](../CONTRIBUTING.md) and [DEVELOPMENT.md](../DEVELOPMENT.md) for more.

## Next Steps

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — understand the chain architecture
- **[README.md](../README.md)** — explore other use cases
- **[AGENTS.md](../AGENTS.md)** — deep dive into design philosophy
- **[GitHub Issues](https://github.com/NVIDIA/nemo-switchyard/issues)** — report bugs or request features
