# Anthropic Proxy Manual

This guide explains how to run the NemoSwitchyard server with Anthropic-compatible API format.

## Overview

The Anthropic proxy provides an Anthropic-compatible `/v1/messages` endpoint that:
- Accepts Anthropic API format requests
- Routes requests through LiteLLM to various backend providers
- Optionally logs traces for RL training data collection

This is designed for use with Claude Code CLI or other Anthropic-compatible clients.

## Prerequisites

1. Python 3.10+ installed
2. Virtual environment set up:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

3. Backend API credentials configured (see [Configuration](#configuration))

## Quick Start

```bash
# Set up your backend credentials
export ANTHROPIC_API_KEY="your-anthropic-api-key"

# Or for other providers via LiteLLM
export OPENAI_API_KEY="your-openai-api-key"

# Start the proxy
./run_switchyard_anthropic.sh
```

## Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--host` | `127.0.0.1` | Host address to bind the server to |
| `--port` | `4000` | Port to bind the server to |
| `--enable-rl-logging` | disabled | Enable RL data logging for trace collection |
| `--rl-log-dir` | `./rl_data` | Directory to save RL training data traces |
| `--reload` | disabled | Enable auto-reload for development |

## Configuration

The Anthropic proxy uses LiteLLM for backend routing, which supports multiple providers through environment variables.

### Anthropic Backend

```bash
export ANTHROPIC_API_KEY="your-anthropic-api-key"
./run_switchyard_anthropic.sh
```

### OpenAI Backend

```bash
export OPENAI_API_KEY="your-openai-api-key"
./run_switchyard_anthropic.sh
```

### Azure OpenAI Backend

```bash
export AZURE_API_KEY="your-azure-api-key"
export AZURE_API_BASE="https://your-resource.openai.azure.com"
export AZURE_API_VERSION="2024-02-15-preview"
./run_switchyard_anthropic.sh
```

### Custom Endpoint (OpenAI-compatible)

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_API_BASE="https://your-custom-endpoint/v1"
./run_switchyard_anthropic.sh
```

### NVIDIA Inference API

```bash
export OPENAI_API_KEY="your-nvidia-api-key"
export OPENAI_API_BASE="https://inference-api.nvidia.com/v1"
export TARGET_MODEL="nvidia/openai/gpt-oss-120b"
./run_switchyard_anthropic.sh
```

See [LiteLLM documentation](https://docs.litellm.ai/docs/providers) for all supported providers.

## Examples

### Basic Usage

```bash
./run_switchyard_anthropic.sh
```

### Custom Port

```bash
./run_switchyard_anthropic.sh --port 8080
```

### Enable RL Data Logging

```bash
./run_switchyard_anthropic.sh --enable-rl-logging --rl-log-dir "./my_traces"
```

### Full Example

```bash
./run_switchyard_anthropic.sh \
  --host 0.0.0.0 \
  --port 4000 \
  --enable-rl-logging \
  --rl-log-dir "./rl_data"
```

### NVIDIA Backend with RL Logging (Complete Example)

This example shows how to run the proxy with NVIDIA Inference API as the backend and RL logging enabled for trace collection:

```bash
# Step 1: Set up credentials (choose one method)

# Option A: Environment variables
export OPENAI_API_KEY="your-nvidia-api-key"
export OPENAI_API_BASE="https://inference-api.nvidia.com/v1"
export TARGET_MODEL="nvidia/openai/gpt-oss-120b"

# Option B: Use the shell script arguments
# (credentials passed directly to the script)

# Step 2: Start the proxy with RL logging enabled
./run_switchyard_anthropic.sh \
  --host 127.0.0.1 \
  --port 8080 \
  --api-key "your-nvidia-api-key" \
  --base-url "https://inference-api.nvidia.com/v1" \
  --model "nvidia/openai/gpt-oss-120b" \
  --enable-rl-logging \
  --rl-log-dir "./traces"

# Step 3: In another terminal, configure Claude Code to use the proxy
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
export ANTHROPIC_API_KEY="any-string"  # Proxy doesn't validate this

# Step 4: Run Claude Code - requests will be routed through the proxy
claude "Hello, what can you help me with?"

# Traces are saved to: ./traces/rl_data_YYYY-MM-DD.jsonl
```

**Using the automated trace collection script:**

For automated trace collection (e.g., on clusters), use the provided test script:

```bash
# Using environment variable for API key
export NVIDIA_API_KEY="your-nvidia-api-key"
./tests/offline_production_tests/run_claude_trace.sh \
  --prompt "Explain binary search algorithm"

# Or pass API key directly
./tests/offline_production_tests/run_claude_trace.sh \
  --api-key "your-nvidia-api-key" \
  --base-url "https://inference-api.nvidia.com/v1" \
  --model "nvidia/openai/gpt-oss-120b" \
  --prompt "Explain binary search algorithm" \
  --max-turns 5

# Read prompt from file
./tests/offline_production_tests/run_claude_trace.sh \
  --prompt-file ./prompts/task1.txt

# Traces are saved to: tmp/claude_traces/
```

See `./tests/offline_production_tests/run_claude_trace.sh --help` for all options.

## Claude Code CLI Setup

To configure Claude Code CLI to use this proxy:

### 1. Set Environment Variables

```bash
# Point Claude Code to the proxy
export ANTHROPIC_BASE_URL="http://127.0.0.1:4000"

# Optionally set an API key (the proxy doesn't validate it)
export ANTHROPIC_API_KEY="any-string"
```

### 2. Verify Connection

1. Start the proxy:
   ```bash
   ./run_switchyard_anthropic.sh
   ```

2. Run a test command with Claude Code:
   ```bash
   claude "Hello, world!"
   ```

3. Check that the proxy received the request (you should see log output).

### Notes

- **API Key**: Claude Code requires `ANTHROPIC_API_KEY` to be set, but the proxy does not validate it. The proxy uses its own environment variables to authenticate with the actual backend.
- **Model**: The model specified by Claude Code is passed through to LiteLLM, which routes it to the appropriate backend.

## API Endpoint

The proxy exposes the Anthropic-compatible endpoint:

```
POST /v1/messages
```

### Request Format

```json
{
  "model": "claude-3-5-sonnet-20241022",
  "max_tokens": 1024,
  "messages": [
    {"role": "user", "content": "Hello!"}
  ]
}
```

### Response Format

Standard Anthropic API response format with streaming support.

## Strategy Chain

The Anthropic proxy uses the following strategy chain:

### Without RL Logging (default)

1. **LiteLLM** - routes request to backend provider

### With RL Logging (`--enable-rl-logging`)

1. **RequestBuffer** - stores original request for logging
2. **LiteLLM** - routes request to backend provider
3. **RLDataLogging** - saves trace data for RL training

## RL Data Logging

When `--enable-rl-logging` is enabled, the proxy saves conversation traces to JSONL files:

```bash
./run_switchyard_anthropic.sh --enable-rl-logging --rl-log-dir "./traces"
```

Traces are saved in the specified directory with daily rotation:
```
traces/
└── rl_data_2026-01-28.jsonl
```

Each trace contains:
- User messages
- Assistant responses
- Tool calls and results
- Model information

### Streaming Support

The Anthropic proxy supports streaming through LiteLLM. However, note that **streaming responses may not fully capture assistant content in RL logs** due to the async nature of streaming.

For complete trace capture, consider using non-streaming requests when collecting training data.

## Troubleshooting

### Connection Refused

Ensure the proxy is running and the port matches your client configuration:
```bash
lsof -i :4000  # Check if something is listening on port 4000
```

### Authentication Errors

Check that your backend API credentials are correctly set:
```bash
echo $ANTHROPIC_API_KEY  # Should show your key
echo $OPENAI_API_KEY     # For OpenAI backend
```

### LiteLLM Errors

If you see LiteLLM-related errors, ensure:
1. The model name is supported by your backend
2. Your API key has access to the requested model
3. The backend endpoint is reachable

### No Traces Logged

If RL logging is enabled but no traces appear:
1. Check that `--enable-rl-logging` flag is set
2. Verify the `--rl-log-dir` path is writable
3. Check proxy logs for any errors

## Comparison with OpenCode Proxy

| Feature | Anthropic Proxy | OpenCode Proxy |
|---------|----------------|----------------|
| API Format | Anthropic (`/v1/messages`) | OpenAI (`/v1/chat/completions`) |
| Backend | LiteLLM (multi-provider) | Direct OpenAI client |
| RL Logging | Optional (`--enable-rl-logging`) | Enabled by default |
| Streaming Logging | Limited | Full support via streaming strategy |
| Debug Mode | Not available | `--debug` flag |
| Model Override | Via LiteLLM | `--model` flag |

Choose the appropriate proxy based on your client:
- **Claude Code** → Anthropic proxy
- **OpenCode** → OpenCode proxy
