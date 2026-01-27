# OpenCode Proxy Manual

This guide explains how to run the AdaptiveLLMProxy server for OpenCode trace collection.

## Prerequisites

1. Python 3.10+ installed
2. Virtual environment set up (optional but recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

## Quick Start

```bash
# Using environment variables
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
./run_proxy_open_code.sh

# Or using CLI arguments
./run_proxy_open_code.sh --api-key "your-api-key" --base-url "https://api.openai.com/v1"
```

## Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--host` | `127.0.0.1` | Host address to bind the server to |
| `--port` | `4000` | Port to bind the server to |
| `--api-key` | (env var) | API key for the backend LLM provider |
| `--base-url` | (env var) | Base URL for the backend LLM API |
| `--model` | (from request) | Model name to use (overrides model in incoming requests) |
| `--rl-log-dir` | `./rl_data` | Directory to save RL training data traces |
| `--debug` | disabled | Enable debug mode to print request/response to terminal |

## Environment Variables

If CLI arguments are not provided, the following environment variables are used as fallback:

| Environment Variable | Description |
|---------------------|-------------|
| `OPENAI_API_KEY` | API key for the backend provider |
| `OPENAI_BASE_URL` | Base URL for the API (preferred) |
| `OPENAI_API_BASE` | Base URL for the API (LiteLLM compatibility) |

**Priority**: CLI arguments > Environment variables

## Examples

### Basic Usage with OpenAI

```bash
export OPENAI_API_KEY="sk-..."
./run_proxy_open_code.sh
```

### Using NVIDIA Inference API

```bash
./run_proxy_open_code.sh \
  --api-key "your-nvidia-api-key" \
  --base-url "https://inference-api.nvidia.com/v1" \
  --model "nvidia/openai/gpt-oss-20b"
```

The `--model` option overrides the model name from incoming requests, useful when the client sends a different model name than what the backend expects.

### Custom Port with Debug Mode

```bash
./run_proxy_open_code.sh --port 8080 --debug
```

### Custom RL Log Directory

```bash
./run_proxy_open_code.sh --rl-log-dir "/path/to/traces"
```

### Full Example

```bash
./run_proxy_open_code.sh \
  --host 0.0.0.0 \
  --port 4000 \
  --api-key "your-api-key" \
  --base-url "https://inference-api.nvidia.com/v1" \
  --model "nvidia/openai/gpt-oss-20b" \
  --rl-log-dir "./my_traces" \
  --debug
```

## Configuring OpenCode

Point OpenCode to use the proxy by setting:

- **API Base URL**: `http://127.0.0.1:4000/v1`
- **API Key**: Any value (the proxy uses its own configured key)

## Output

When running, the proxy will:

1. Start a server on the specified host:port
2. Accept OpenAI-compatible requests at `/v1/chat/completions`
3. Forward requests to the configured backend
4. Log traces to the RL log directory for training data collection

### Debug Mode

With `--debug` enabled, you'll see the full request and response printed to the terminal, useful for troubleshooting.

## Strategy Chain

The OpenCode proxy uses the following strategy chain:

1. **Debug** (if enabled) - prints incoming request
2. **RequestBuffer** - stores original request for logging
3. **OpenAIClient** - forwards request to backend LLM
4. **RLDataLogging** - saves trace data for RL training
5. **Debug** (if enabled) - prints response
