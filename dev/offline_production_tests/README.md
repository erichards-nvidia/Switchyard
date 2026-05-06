# Integration Tests

This directory contains end-to-end integration tests for both OpenCode and Claude Code proxies.

## Overview

These tests verify the full flow for both proxy types:

**OpenCode (OpenAI format):**
```
OpenCode CLI → OpenAI Proxy Server → NVIDIA API → RL Data Logs
```

**Claude Code (Anthropic format):**
```
Claude Code CLI → Anthropic Proxy Server → NVIDIA API → RL Data Logs
```

The tests:
1. Start the proxy server as a subprocess
2. Run CLI commands (OpenCode or Claude Code) against the proxy
3. Verify RL traces are logged correctly
4. Shut down the proxy server

## Quick Start

### V2 launcher smoke tests

Use the verifier for the Basic Local Coding Agent UX before running the older
trace-collection suites:

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"

nemo-switchyard verify proxy --model nvidia/moonshotai/kimi-k2.6
nemo-switchyard verify claude --model aws/anthropic/bedrock-claude-opus-4-7
nemo-switchyard verify codex --model nvidia/moonshotai/kimi-k2.6
```

The matching pytest production gate is:

```bash
pytest tests/offline_production_tests/v2/test_verify_e2e.py -v
```

### Option 1: Standalone Script (Claude Code)

The fastest way to test Claude Code trace collection:

```bash
# Set your API key
export NVIDIA_API_KEY="your-nvidia-api-key"

# Run a simple test
./tests/offline_production_tests/run_claude_trace.sh --prompt "Say hello"

# Traces are saved to: tmp/claude_traces/rl_data_YYYY-MM-DD.jsonl
```

### Option 2: Pytest (Full Test Suite)

```bash
# Install dev dependencies
./setup.sh --dev

# Set API key
export NVIDIA_API_KEY="your-nvidia-api-key"

# Run all integration tests
pytest tests/offline_production_tests/ -v

# Run only Claude Code tests
pytest tests/offline_production_tests/test_claude_switchyard.py -v

# Run only OpenCode tests
pytest tests/offline_production_tests/test_opencode_switchyard.py -v
```

## Prerequisites

1. **Python environment** with dev dependencies installed:
   ```bash
   ./setup.sh --dev
   ```

2. **OpenCode CLI** installed and configured (for OpenCode tests):
   ```bash
   which opencode  # Should return a path
   ```

3. **Claude Code CLI** installed (for Claude Code tests):
   ```bash
   # Check if installed
   which claude  # Should return a path
   claude --version  # Should show version

   # Install if needed
   npm install -g @anthropic-ai/claude-code
   ```

5. **OpenCode configured to use port 4000** - Your `~/.config/opencode/opencode.json` must have:
   ```json
   "baseURL": "http://127.0.0.1:4000/v1"
   ```

6. **NVIDIA API credentials** (one of the following):
   - Environment variable: `NVIDIA_API_KEY`
   - Secrets file: `secrets/secrets.json`

7. **Port 4000 available** - Make sure no other process is using port 4000:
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

**Note:** Tests are configured to stop on first failure (`-x` by default in `pyproject.toml`).
This is intentional for production tests since each test involves API calls and can be slow.
To run all tests even if some fail, use `--no-x`:

```bash
pytest tests/offline_production_tests/ -v --no-x
```

### Run All Integration Tests

```bash
pytest tests/offline_production_tests/ -v
```

### Run Only OpenCode Tests

```bash
pytest tests/offline_production_tests/test_opencode_switchyard.py -v
```

### Run Only Claude Code Tests

```bash
pytest tests/offline_production_tests/test_claude_switchyard.py -v
```

### Run a Specific Test

```bash
pytest tests/offline_production_tests/test_opencode_switchyard.py::TestOpenCodeProxy::test_simple_prompt_returns_success -v
pytest tests/offline_production_tests/test_claude_switchyard.py::TestClaudeProxy::test_simple_prompt_returns_success -v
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

### Running Claude Proxy Integration Tests (Detailed)

**Quick Command:**

```bash
# Kill any existing proxy on port 8080
lsof -ti :8080 | xargs kill -9 2>/dev/null || true

# Run all Claude proxy tests
NVIDIA_API_KEY="your-nvidia-api-key" \
NVIDIA_BASE_URL="https://inference-api.nvidia.com/v1" \
NVIDIA_MODEL="nvidia/openai/gpt-oss-20b" \
.venv/bin/pytest tests/offline_production_tests/test_claude_switchyard.py -v --timeout=180
```

**Alternative: Using Environment Variables:**

```bash
# Set environment variables
export NVIDIA_API_KEY="your-nvidia-api-key"
export NVIDIA_BASE_URL="https://inference-api.nvidia.com/v1"
export NVIDIA_MODEL="nvidia/openai/gpt-oss-20b"

# Kill any existing proxy
lsof -ti :8080 | xargs kill -9 2>/dev/null || true

# Run tests
.venv/bin/pytest tests/offline_production_tests/test_claude_switchyard.py -v --timeout=180
```

**Run Specific Test Classes:**

```bash
# Basic proxy tests only (fastest)
.venv/bin/pytest tests/offline_production_tests/test_claude_switchyard.py::TestClaudeProxy -v

# Trace validation tests
.venv/bin/pytest tests/offline_production_tests/test_claude_switchyard.py::TestClaudeTraceValidation -v

# Edge cases (Unicode, special chars, etc.)
.venv/bin/pytest tests/offline_production_tests/test_claude_switchyard.py::TestClaudeEdgeCases -v

# Data integrity tests
.venv/bin/pytest tests/offline_production_tests/test_claude_switchyard.py::TestClaudeTraceDataIntegrity -v
```

**What the Claude Tests Verify:**

1. Claude CLI works with the proxy
2. Traces are logged with user messages, assistant responses
3. Streaming responses are captured correctly
4. Model override (`TARGET_MODEL`) is applied
5. Edge cases (Unicode, special chars, long prompts) work

## Test Classes

### Claude Code Tests (test_claude_switchyard.py)

| Class | Description |
|-------|-------------|
| `TestClaudeProxy` | Basic single-turn tests (prompt success, trace logging, user/assistant messages) |
| `TestClaudeTraceValidation` | UUID uniqueness, message structure validation |
| `TestClaudeEdgeCases` | Unicode, special chars, JSON content, long prompts, code snippets |
| `TestClaudeTraceDataIntegrity` | Exact prompt capture, valid JSONL format, no data mixing |

### OpenCode Tests (test_opencode_switchyard.py)

### TestOpenCodeProxy (Basic Single-Turn Tests)

| Test | Description |
|------|-------------|
| `test_simple_prompt_returns_success` | Verifies OpenCode CLI returns exit code 0 |
| `test_trace_is_logged` | Verifies a trace file is created |
| `test_trace_contains_user_message` | Verifies the user prompt is in the trace |
| `test_trace_contains_assistant_response` | Verifies the assistant response is captured (streaming) |
| `test_trace_has_required_fields` | Verifies trace has uuid, messages, tools, etc. |
| `test_multiple_requests_create_multiple_traces` | Verifies multiple requests create multiple traces |

### TestMultiTurnConversation (Multi-Turn Session Tests)

| Test | Description |
|------|-------------|
| `test_two_turn_conversation` | Two prompts in same session with context retention |
| `test_continue_last_session` | Use `--continue` flag to resume last session |
| `test_conversation_context_preserved` | Verify context is preserved across turns |
| `test_multi_turn_traces_logged` | Each turn creates a trace entry |

### TestBuiltinToolCalling (OpenCode Built-in Tools)

| Test | Description |
|------|-------------|
| `test_file_read_tool` | Ask to read a file, verify tool is triggered |
| `test_shell_command_tool` | Ask to run a shell command |
| `test_grep_search_tool` | Ask to search for a pattern |
| `test_multi_tool_sequence` | Task requiring multiple tool calls |
| `test_tool_calls_logged_in_trace` | Verify tool_calls array is populated |

### TestMCPToolCalling (Mock MCP Tools)

Tests use `opencode_integration_tests.json` (via `OPENCODE_CONFIG` env var) that
registers a mock MCP server with fake tools, isolating tests from real external services.

| Test | Description |
|------|-------------|
| `test_weather_tool` | Ask for weather, verify MCP tool integration |
| `test_location_tool` | Ask for location |
| `test_search_tool` | Ask to search the web |
| `test_stock_price_tool` | Ask for stock price |
| `test_multi_mcp_tools` | Task requiring multiple MCP tools |
| `test_mcp_tool_calls_in_trace` | Verify MCP tool calls logged in trace |
| `test_mcp_tool_with_parameters` | Verify tool parameters are captured |

### TestLongConversations (Extended Session Tests)

| Test | Description |
|------|-------------|
| `test_five_turn_conversation` | Five sequential prompts in same session |
| `test_ten_turn_conversation` | Ten prompts to test extended context |
| `test_large_context_window` | Build up significant context |
| `test_mixed_tool_long_conversation` | Long conversation with tool usage |

### TestTraceValidation (Comprehensive Trace Field Validation)

| Test | Description |
|------|-------------|
| `test_trace_uuid_unique` | Each trace has unique UUID |
| `test_trace_messages_structure` | Messages array has correct structure |
| `test_trace_tool_definitions` | Tools array is present |
| `test_trace_assistant_tool_calls` | Assistant tool_calls are captured |
| `test_trace_is_valid_flag` | is_valid flag is set correctly |
| `test_trace_tool_choice_field` | tool_choice field is present |
| `test_trace_has_user_and_assistant` | Both user and assistant messages present |
| `test_multiple_traces_all_valid_structure` | All traces have valid structure |

### TestEdgeCases (Edge Cases and Unusual Inputs)

| Test | Description |
|------|-------------|
| `test_empty_prompt` | Handling of empty prompt |
| `test_whitespace_only_prompt` | Handling of whitespace-only prompt |
| `test_very_long_prompt` | Handling of very long prompt (~10KB) |
| `test_special_characters_prompt` | Handling of special characters (!@#$%^&*) |
| `test_unicode_prompt` | Handling of Unicode (Chinese, Japanese, Korean, Arabic, Hebrew) |
| `test_emoji_prompt` | Handling of emoji characters |
| `test_newlines_in_prompt` | Handling of multi-line prompts |
| `test_json_like_prompt` | Handling of JSON-like content |
| `test_code_in_prompt` | Handling of code snippets |

### TestToolContentValidation (Deep Tool Call Validation)

| Test | Description |
|------|-------------|
| `test_file_read_tool_arguments` | Validates file read tool captures correct path argument |
| `test_shell_command_tool_arguments` | Validates shell command tool captures command argument |
| `test_tool_result_captured` | Validates tool results are captured in trace |
| `test_tool_call_id_consistency` | Validates tool_call_id in results matches call ids |
| `test_multiple_tool_calls_captured` | Validates multiple tool calls in single response |
| `test_tool_definitions_structure` | Validates tool definitions have correct structure |
| `test_tool_choice_values` | Validates tool_choice has valid values |
| `test_mcp_tool_arguments_captured` | Validates MCP tool arguments are captured |
| `test_tool_error_handling` | Validates tool errors are captured in trace |

## Troubleshooting

### Tests Skipped with "NVIDIA API key not found"

Set up credentials using one of the methods in [Setup Credentials](#setup-credentials).

### Server Failed to Start

Check that:
- The `nemo-switchyard-opencode` command is available (run `pip install -e .`)
- No other process is using the test port (tests use random free ports)
- Your NVIDIA API key is valid

### OpenCode Command Not Found

Install OpenCode CLI:
```bash
# Check OpenCode documentation for installation instructions
```

### Claude Command Not Found

Install Claude Code CLI:
```bash
npm install -g @anthropic-ai/claude-code
```

Or if tests are skipped with "Claude CLI not installed":
```bash
# Verify installation
which claude
claude --version
```

### Timeout Errors

Tests have a default 60-second timeout (reduced since mock MCP tools respond instantly).
If your network is slow, you can increase it:
```bash
pytest tests/offline_production_tests/ -v --timeout=120
```

## Configuration

Tests use the following defaults (can be overridden via environment variables):

| Variable | Default | Description |
|----------|---------|-------------|
| `NVIDIA_API_KEY` | (from secrets) | API key for NVIDIA |
| `NVIDIA_BASE_URL` | `https://inference-api.nvidia.com/v1` | API base URL |
| `NVIDIA_MODEL` | `nvidia/openai/gpt-oss-20b` | Model to use |

## Test Data Location

RL data logs from integration tests are written to timestamped directories:

```
tmp/rl_data_YYYYMMDD_HHMMSS/
```

For example, running tests 3 times creates:
```
tmp/
├── rl_data_20240130_153045/
├── rl_data_20240130_160122/
└── rl_data_20240130_162315/
```

This directory is:
- **Git-ignored** - won't be committed
- **Timestamped** - each test run gets a unique folder
- **Persisted by default** - traces are kept for inspection after tests

To inspect test traces:
```bash
# List all test run directories
ls -la tmp/

# View traces from most recent run
ls -la tmp/rl_data_*/

# View latest trace (pretty-printed, from most recent session file)
cat tmp/rl_data_*/*.json | python -m json.tool | head -100
```

To automatically clean up traces after tests:
```bash
CLEANUP_TRACES=1 pytest tests/offline_production_tests/ -v
```

To manually clean up old test data:
```bash
rm -rf tmp/rl_data_*
```

## Standalone Claude Trace Collection Script

The `run_claude_trace.sh` script provides a standalone way to collect traces without pytest:

### Basic Usage

```bash
# Using environment variable for API key
export NVIDIA_API_KEY="your-key"
./tests/offline_production_tests/run_claude_trace.sh --prompt "Explain binary search"

# Using command line API key
./tests/offline_production_tests/run_claude_trace.sh \
  --api-key "your-key" \
  --prompt "Explain binary search"

# Using secrets file
cp secrets/secrets.template.json secrets/secrets.json
# Edit secrets/secrets.json with your API key
./tests/offline_production_tests/run_claude_trace.sh --prompt "Explain binary search"
```

### Script Options

| Option | Default | Description |
|--------|---------|-------------|
| `--api-key KEY` | (from env/secrets) | API key for NVIDIA |
| `--base-url URL` | `https://inference-api.nvidia.com/v1` | Backend API URL |
| `--model MODEL` | `nvidia/openai/gpt-oss-120b` | Target model |
| `--port PORT` | `8080` | Proxy port |
| `--prompt TEXT` | (required) | Prompt to send |
| `--prompt-file FILE` | - | Read prompt from file |
| `--stdin` | - | Read prompt from stdin |
| `--max-turns N` | `10` | Max agentic turns |
| `--timeout SECONDS` | `120` | Request timeout |
| `--rl-log-dir DIR` | `./tmp/claude_traces` | Trace output directory |

### Verifying Trace Generation

```bash
# Check trace file exists
ls -la tmp/claude_traces/

# Verify trace structure
cat tmp/claude_traces/rl_data_*.jsonl | python3 -c "
import json, sys
for line in sys.stdin:
    trace = json.loads(line)
    print(f'UUID: {trace.get(\"uuid\")}')
    print(f'Messages: {len(trace.get(\"messages\", []))}')
"
```

## Files Structure

```
tests/offline_production_tests/
├── conftest.py                  # Pytest fixtures and helper functions
├── mock_mcp_server.py           # Mock MCP server with dummy tools
├── test_opencode_switchyard.py  # OpenCode proxy tests (OpenAI format)
├── test_claude_switchyard.py    # Claude Code proxy tests (Anthropic format)
├── run_claude_trace.sh          # Standalone Claude trace collection script
├── v2/                          # V2 (SwitchyardV2) production e2e tests
│   └── __init__.py              # Inherits fixtures from parent conftest.py
└── README.md                    # This file

project/data_collection/
└── opencode_integration_tests.json  # OpenCode config template for tests
```

### V2 Production E2E Tests (`v2/`)

The `v2/` subfolder groups end-to-end tests that exercise the
`SwitchyardV2` chain through the `nemo-switchyard` CLI
(`switchyard_v2_cli.py`) — parallel to the V1 subprocess-based tests in
this directory. Pytest fixtures defined in `conftest.py` (credential
loading, free-port discovery, server wait/retry helpers, rate-limit
delays) are inherited by `v2/` automatically:

```bash
# Run V1 production e2e tests only (opencode, claude, orchestrator, routellm, etc.)
pytest tests/offline_production_tests/ -v --ignore=tests/offline_production_tests/v2

# Run V2 production e2e tests only
pytest tests/offline_production_tests/v2/ -v
```

### OpenCode Config for Tests

The `project/data_collection/opencode_integration_tests.json` is a template OpenCode configuration that:

1. **Points to the test proxy** at `http://127.0.0.1:4000/v1`
2. **Adds mock MCP tools** for isolated testing

**IMPORTANT:** The mock MCP tools are **additive** - OpenCode's built-in tools
(file read, shell, grep, etc.) remain fully available. The config only adds
our mock MCP server as an additional tool provider, it does NOT disable any
of OpenCode's native capabilities.

During tests, the `mcp_config_file` fixture:
1. Loads this template from `project/data_collection/opencode_integration_tests.json`
2. **Loads `apiKey`** from `secrets/secrets.json` (or `NVIDIA_API_KEY` env var)
3. Updates the MCP command path to absolute (for portability)
4. Writes to a temp file
5. Sets `OPENCODE_CONFIG` env var when running OpenCode CLI

This ensures MCP tool tests use our mock server instead of real external services,
while still allowing OpenCode to use its built-in tools.

### Mock MCP Server

The `mock_mcp_server.py` provides a simple MCP server with dummy tools for testing:

| Tool | Description |
|------|-------------|
| `get_weather` | Returns mock weather data for a location |
| `get_location` | Returns mock current location |
| `search_web` | Returns mock search results |
| `get_stock_price` | Returns mock stock price |
| `send_email` | Returns mock email success |
| `get_current_time` | Returns current time |
| `calculate` | Evaluates basic math expressions |

### Session Management

Tests use OpenCode CLI's session flags for multi-turn conversations:

- `--session <ID>`: Continue a specific session by ID
- `--continue` / `-c`: Continue the last session

Example:
```bash
# First turn - creates new session
opencode run "My name is Alice" --session test-session-001

# Second turn - continues same session
opencode run "What is my name?" --session test-session-001
```

## Notes

- Tests use `--format json` with OpenCode to disable streaming output format
- The streaming data logging strategy captures assistant responses even with streaming enabled
- The proxy server is started once per test module (not per test) for efficiency
- Multi-turn tests use session IDs to maintain conversation context
- Mock MCP tools return predictable dummy data for testing purposes
