# Integration Tests

This directory contains end-to-end integration tests for the OpenCode proxy.

## Overview

These tests verify the full flow:

```
OpenCode CLI → Proxy Server → NVIDIA API → RL Data Logs
```

The tests:
1. Start the proxy server as a subprocess
2. Run OpenCode CLI commands against the proxy
3. Verify RL traces are logged correctly
4. Shut down the proxy server

## Prerequisites

1. **Python environment** with dev dependencies installed:
   ```bash
   ./setup.sh --dev
   ```

2. **OpenCode CLI** installed and configured:
   ```bash
   which opencode  # Should return a path
   ```

3. **OpenCode configured to use port 4000** - Your `~/.config/opencode/opencode.json` must have:
   ```json
   "baseURL": "http://127.0.0.1:4000/v1"
   ```

4. **NVIDIA API credentials** (one of the following):
   - Environment variable: `NVIDIA_API_KEY`
   - Secrets file: `secrets/secrets.json`

5. **Port 4000 available** - Make sure no other process is using port 4000:
   ```bash
   lsof -i :4000  # Should return nothing
   ```

## Setup Credentials

### Option 1: Environment Variable

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"
```

### Option 2: Secrets File (Recommended for Local Dev)

```bash
# From repo root
cp secrets/secrets.template.json secrets/secrets.json
```

Then edit `secrets/secrets.json`:
```json
{
  "nvidia": {
    "api_key": "your-actual-api-key",
    "base_url": "https://inference-api.nvidia.com/v1",
    "model": "nvidia/openai/gpt-oss-20b"
  }
}
```

## Running Tests

### Run All Integration Tests

```bash
pytest tests/offline_production_tests/ -v
```

### Run a Specific Test

```bash
pytest tests/offline_production_tests/test_opencode_proxy.py::TestOpenCodeProxy::test_simple_prompt_returns_success -v
```

### Run with Verbose Output

```bash
pytest tests/offline_production_tests/ -v -s
```

### Run Only Integration Tests (Skip Unit Tests)

```bash
pytest -m integration -v
```

### Skip Integration Tests (Run Only Unit Tests)

```bash
pytest -m "not integration" -v
```

## Test Cases

| Test | Description |
|------|-------------|
| `test_simple_prompt_returns_success` | Verifies OpenCode CLI returns exit code 0 |
| `test_trace_is_logged` | Verifies a trace file is created |
| `test_trace_contains_user_message` | Verifies the user prompt is in the trace |
| `test_trace_contains_assistant_response` | Verifies the assistant response is captured (streaming) |
| `test_trace_has_required_fields` | Verifies trace has uuid, messages, tools, etc. |
| `test_multiple_requests_create_multiple_traces` | Verifies multiple requests create multiple traces |

## Troubleshooting

### Tests Skipped with "NVIDIA API key not found"

Set up credentials using one of the methods in [Setup Credentials](#setup-credentials).

### Server Failed to Start

Check that:
- The `adaptive-llm-proxy-opencode` command is available (run `pip install -e .`)
- No other process is using the test port (tests use random free ports)
- Your NVIDIA API key is valid

### OpenCode Command Not Found

Install OpenCode CLI:
```bash
# Check OpenCode documentation for installation instructions
```

### Timeout Errors

Tests have a default 120-second timeout. If your network is slow, you can increase it:
```bash
pytest tests/offline_production_tests/ -v --timeout=300
```

## Configuration

Tests use the following defaults (can be overridden via environment variables):

| Variable | Default | Description |
|----------|---------|-------------|
| `NVIDIA_API_KEY` | (from secrets) | API key for NVIDIA |
| `NVIDIA_BASE_URL` | `https://inference-api.nvidia.com/v1` | API base URL |
| `NVIDIA_MODEL` | `nvidia/openai/gpt-oss-20b` | Model to use |

## Test Data Location

RL data logs from integration tests are written to:

```
tmp/rl_data/
```

This directory is:
- **Git-ignored** - won't be committed
- **Persisted** - data remains after tests for inspection
- **Manual cleanup** - clear with `rm -rf tmp/rl_data/*` if needed

To inspect test traces:
```bash
# View latest trace
tail -1 tmp/rl_data/*.jsonl | python -m json.tool

# List all trace files
ls -la tmp/rl_data/
```

## Notes

- Tests use `--format json` with OpenCode to disable streaming output format
- The streaming data logging strategy captures assistant responses even with streaming enabled
- The proxy server is started once per test module (not per test) for efficiency
