# OpenCode Proxy Manual

This guide explains how to run the NemoSwitchyard server for OpenCode trace collection.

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
./run_switchyard_opencode.sh

# Or using CLI arguments
./run_switchyard_opencode.sh --api-key "your-api-key" --base-url "https://api.openai.com/v1"
```

## Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--host` | `127.0.0.1` | Host address to bind the server to |
| `--port` | `4000` | Port to bind the server to |
| `--api-key` | (env var) | API key for the backend LLM provider |
| `--base-url` | (env var) | Base URL for the backend LLM API |
| `--model` | (from request) | Optional model name override (if not set, uses model from client request) |
| `--rl-log-dir` | `./rl_data` | Directory to save RL training data traces |
| `--debug` | disabled | Enable debug mode to print request/response to terminal |
| `--debug-truncate` | `0` (none) | Max characters in debug output (0 = no truncation) |

## Environment Variables

If CLI arguments are not provided, the following environment variables are used as fallback:

| Environment Variable | Description |
|---------------------|-------------|
| `OPENAI_API_KEY` | API key for the backend provider |
| `OPENAI_BASE_URL` | Base URL for the API (preferred) |
| `OPENAI_API_BASE` | Base URL for the API (LiteLLM compatibility) |

**Priority**: CLI arguments > Environment variables

## Secrets File (for Integration Tests)

For integration testing, you can use a secrets file instead of environment variables:

1. Copy the template:
   ```bash
   cp secrets/secrets.template.json secrets/secrets.json
   ```

2. Edit `secrets/secrets.json` with your credentials:
   ```json
   {
     "nvidia": {
       "api_key": "your-actual-api-key",
       "base_url": "https://inference-api.nvidia.com/v1",
       "model": "nvidia/openai/gpt-oss-20b"
     }
   }
   ```

The `secrets/` folder is git-ignored (except the template), so your credentials won't be committed.

**Priority for integration tests**: Environment variables > Secrets file

## Examples

### Basic Usage with OpenAI

```bash
export OPENAI_API_KEY="sk-..."
./run_switchyard_opencode.sh
```

### Using NVIDIA Inference API

```bash
./run_switchyard_opencode.sh \
  --api-key "your-nvidia-api-key" \
  --base-url "https://inference-api.nvidia.com/v1" \
  --model "nvidia/openai/gpt-oss-20b"
```

The `--model` option overrides the model name from incoming requests, useful when the client sends a different model name than what the backend expects.

### Custom Port with Debug Mode

```bash
./run_switchyard_opencode.sh --port 8080 --debug
```

### Custom RL Log Directory

```bash
./run_switchyard_opencode.sh --rl-log-dir "/path/to/traces"
```

### Full Example

```bash
./run_switchyard_opencode.sh \
  --host 0.0.0.0 \
  --port 4000 \
  --api-key "your-api-key" \
  --base-url "https://inference-api.nvidia.com/v1" \
  --model "nvidia/openai/gpt-oss-20b" \
  --rl-log-dir "./my_traces" \
  --debug
```

## Launch Programmatically

Instead of using the shell script, you can start the server programmatically in Python. This offers more flexibility for custom configurations, dynamic settings, or embedding the server in larger applications.

A ready-to-use script is provided at the repo root: `run_switchyard_opencode.py`

```bash
# Basic usage (model name comes from client request)
python run_switchyard_opencode.py --host 127.0.0.1 --port 4000 --base-url "http://127.0.0.1:5000/v1" --api-key dummy

# With model override (optional - use if client sends wrong model name)
python run_switchyard_opencode.py --host 127.0.0.1 --port 4000 --base-url "http://127.0.0.1:5000/v1" --api-key dummy --model "your-model"

# With debug enabled
python run_switchyard_opencode.py --host 127.0.0.1 --port 4000 --base-url "http://127.0.0.1:5000/v1" --api-key dummy --debug
```

### Python Script Options

The script accepts the same options as the shell script:

| Option | Default | Description |
|--------|---------|-------------|
| `--host` | `127.0.0.1` | Host address to bind the server to |
| `--port`, `-p` | `4000` | Port to bind the server to |
| `--api-key` | (env var) | API key for the backend LLM provider |
| `--base-url` | (env var) | Base URL for the backend LLM API |
| `--model` | (from request) | Optional model name override (uses client's model if not set) |
| `--rl-log-dir` | `./rl_data` | Directory for RL trace logs |
| `--debug` | disabled | Print request/response to terminal |
| `--debug-truncate` | none | Max characters in debug output |
| `--async-mode` | disabled | Buffer writes instead of immediate flush |
| `--reload` | disabled | Enable auto-reload for development |

Show all options with:

```bash
python run_switchyard_opencode.py --help
```

## OpenCode CLI Setup

To configure OpenCode CLI to use this proxy:

### 1. Create or Edit Configuration File

Create/edit `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "nvidia_internal/openai/gpt-oss-120b",
  "provider": {
    "nvidia_internal": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:4000/v1",
        "apiKey": "any-random-string",
        "temperature": 0.7,
        "maxTokens": 1024
      },
      "models": {
        "openai/gpt-oss-120b": {
          "name": "NVIDIA GPT 120B"
        }
      }
    }
  }
}
```

**Note on `apiKey`**: The API key in this config can be any random string. The proxy does not use this key - it uses the `--api-key` argument or `OPENAI_API_KEY` environment variable to authenticate with the backend instead.

**Note on `model`**: The model name in this config also does not matter when using the proxy with the `--model` argument. The proxy will override whatever model OpenCode sends with the model specified via `--model` CLI argument.

### 2. Important: Disable Streaming for Trace Collection

**Streaming is NOT supported for RL trace collection.** The RL data logging strategy cannot capture assistant responses from streaming requests.

To collect traces, use the OpenCode CLI with `--format json` which disables streaming:

```bash
opencode run "your prompt here" --format json
```

Examples:

```bash
# Simple prompt
opencode run "hi" --format json

# Multi-line or complex prompts
opencode run "explain how to implement a binary search tree" --format json
```

The `--format json` flag forces OpenCode to use non-streaming mode, allowing the proxy to capture the complete response for RL training data.

### 3. Verify Connection

1. Start the proxy:
   ```bash
   ./run_switchyard_opencode.sh --api-key "your-backend-key" --base-url "https://your-backend/v1" --debug
   ```

2. Run a test command:
   ```bash
   opencode run "hi" --format json
   ```

3. Check the proxy terminal - you should see the request/response printed (if `--debug` is enabled), and a new trace file should appear in the `rl_data/` directory.

### Notes

- **API Key**: The `apiKey` in OpenCode's config is ignored by the proxy. The proxy authenticates with the backend using its own `--api-key` or `OPENAI_API_KEY` environment variable.
- **Model**: The `model` in OpenCode's config is ignored when the proxy is started with `--model`. The proxy overrides the model from incoming requests with its `--model` argument.
- **Streaming**: OpenCode uses streaming by default, but **streaming is NOT supported for RL trace collection**. Always use `opencode run "prompt" --format json` to disable streaming when collecting training data.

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
4. **StreamingDataLogging** - captures streaming responses and saves traces for RL training
5. **Debug** (if enabled) - prints response
