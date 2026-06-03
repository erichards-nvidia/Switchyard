# CLI Reference

This page is the canonical reference for every `switchyard` subcommand. It mirrors the output of `switchyard --help` and `switchyard <verb> --help` — if you spot drift, file a docs ticket. Tutorials and recipes live in [Getting Started](GETTING_STARTED.md); this page is reference material only.

## Verbs at a glance

| Verb | Audience | What it does |
|---|---|---|
| [`serve`](#switchyard-serve) | Ops | Long-running proxy server. Loads a YAML routing bundle and exposes all three inbound formats (OpenAI Chat Completions, Anthropic Messages, OpenAI Responses) on one port. |
| [`launch claude`](#switchyard-launch-claude) | Dev | Spawns Claude Code against a local proxy. Auto-picks a free port, sets `ANTHROPIC_*` env vars, tears the proxy down when Claude exits. `--smoke` runs a one-shot harness round-trip and exits. |
| [`launch codex`](#switchyard-launch-codex) | Dev | Same shape for OpenAI Codex CLI; injects a transient `switchyard` provider via repeated `-c` flags. `--smoke` is also supported. |
| [`launch openclaw`](#switchyard-launch-openclaw) | Dev | Same shape for OpenClaw; writes a transient `openclaw.json` and points OpenClaw at it via `OPENCLAW_STATE_DIR` / `OPENCLAW_CONFIG_PATH`. `--smoke` is also supported. |
| [`configure`](#switchyard-configure) | Both | Persists user-level defaults under `~/.config/switchyard/` (provider credentials, per-launcher model defaults, saved routing-profile path). With `--show`, also prints resolved provider, API-key source, and harness binary paths (and optional `GET /models` probe via `--check`). With `--list-models`, also prints a ranked / searchable list of the backend's models. |
| [`verify`](#switchyard-verify) | Ops | Sequenced pass/fail checklist for proxy + backend only. K8s readiness probe / CI install gate. No harness binary required. For harness-driven smoke tests, see `launch {claude,codex,openclaw} --smoke`. |

## Cross-cutting flag families

Most flags appear on more than one verb. Definitions live here so the per-verb sections can stay short.

### Credentials and endpoint

| Flag | Purpose |
|---|---|
| `--api-key VALUE` | API key for the backend. Resolves through the [API-key waterfall](#api-key-resolution). |
| `--base-url URL` | Backend base URL. Resolves through the [base-URL waterfall](#base-url-resolution). |
| `--provider ID` | Provider id for saved configuration (default: `nvidia`). Used by `configure` (setup, `--show`, and `--list-models`). |

### Routing

Routing policies that used to be standalone CLI verbs (`passthrough`, `random-routing`, `latency-service`) live in routing-profile YAML files. Two flags drive routing on `serve` and the launchers:

| Flag | Purpose |
|---|---|
| `--model ID` | Single-model passthrough. Every request is rewritten to `model=ID` and forwarded to `--base-url`. |
| `--routing-profiles PATH` | Path to a routing-profile YAML bundle. Each entry under `routes:` builds its own chain (`model`, `passthrough`, `random_routing`, `routellm`, `cascade`, `deterministic`, `plan_execute`, `latency_service`, or `noop`). Falls back to the path persisted by `configure --routing-profiles PATH` when omitted. |

On the launchers, the two flags are alternative entry points: pass `--model` for single-model use, `--routing-profiles` for a YAML bundle. The first YAML route becomes the initial launcher model when `--model` is omitted.

### LLM-as-classifier routing (launchers only)

LLM-as-classifier routing — a per-request classifier picks strong vs. weak instead of a coin flip.

For `launch claude`, `launch codex`, and `launch openclaw`, this is the **implicit default** when neither `--model` nor `--routing-profiles` is given. The validated coding-agent trio fills in:

- Strong: `aws/anthropic/bedrock-claude-opus-4-7`
- Weak: `nvidia/nvidia/nemotron-3-super-v3`
- Classifier: `nvidia/deepseek-ai/deepseek-v4-flash`

> **Known issue (Claude Code + MCP):** Bedrock enforces a 64-char `toolSpec.name` cap; Claude Code's MCP bridge injects names like `mcp__plugin_microsoft_docs_microsoft_learn__microsoft_code_sample_search` (72 chars), producing `BedrockException` 400s on tool-bearing requests until a request-side rewriter lands. Swap to `--model azure/anthropic/claude-opus-4-6` or a routing-profile YAML if you hit this.

The tier overrides tune the default trio without writing a full YAML bundle:

| Flag | Purpose |
|---|---|
| `--weak-model ID` | Override the weak-tier model id (default: `nvidia/nvidia/nemotron-3-super-v3`). |
| `--classifier-model ID` | Override the classifier LLM (default: `nvidia/deepseek-ai/deepseek-v4-flash`). |
| `--profile NAME` | Classifier profile: `general`, `coding_agent` (default), or `openclaw`. |
| `--classifier-min-confidence FLOAT` | Tier-selector confidence floor in `[0.0, 1.0]`. Below this, fall back to the strong tier. Default `0.0`. |

Passing `--model X` or `--routing-profiles FILE` opts out of the LLM-as-classifier default.

### Plan-execute (`type: plan_execute` route)

> **Migration note.** Plan-execute is now configured via a `type: plan_execute` route in a `--routing-profiles` YAML bundle. The previous `--plan-execute` launcher flag has been removed.

A strong-planner / weak-executor chain. Each turn a strong planner emits a decomposition (cadence 2 by default); the plan is prefilled as an `assistant` turn so a cheap executor continues from it. The rationale (paraphrased from commit `ca5fcd8a`): planning is the high-leverage cognitive task and a bad plan poisons the run, so it's worth paying a strong model for, while well-decomposed steps are mechanical enough for a cheap executor — and for multi-step tasks the executor cost dominates, so cheap execution is where the savings come from.

Add a `type: plan_execute` (alias `plan`) route to a routing-profiles bundle and serve it with `switchyard serve --routing-profiles FILE` or `switchyard launch <agent> --routing-profiles FILE`:

```yaml
# plan-execute.yaml
routes:
  plan-execute:
    type: plan_execute
    cadence_n: 2                 # plan every N assistant turns
    disable_reasoning: false     # planner extra_body thinking toggle (optional)
    fail_open: true              # planner errors fall through to the executor (optional)
    enable_stats: true           # optional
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
switchyard launch codex --routing-profiles plan-execute.yaml
```

`planner` and `executor` each accept either a model-id string or a mapping (`model`, `api_key`, `base_url`, `format`, `timeout_secs`); scalar options include `cadence_n`, `disable_reasoning`, `fail_open`, `enable_stats`, and `fallback_target_on_evict`. Per-tier credentials cascade from the bundle and route `defaults` when omitted. Omitting `planner`/`executor` entirely falls back to the shipping preset — planner `azure/anthropic/claude-opus-4-6`, executor `nvidia/nvidia/nemotron-3-super-v3`, cadence 2 — so a minimal route reproduces the retired `--plan-execute` flag:

```yaml
# plan-execute-minimal.yaml
routes:
  plan-execute:
    type: plan_execute
```

### Intake sink (launchers only)

Wire intake logging into both the in-process proxy and the spawned client.

| Flag | Purpose |
|---|---|
| `--enable-intake` | Enable the Intake sink. Defaults to NMP SDK credentials (`nmp auth login` once). |
| `--intake-base-url URL` | Override intake base URL. |
| `--intake-workspace NAME` | Override workspace for Intake records. |
| `--intake-api-key VALUE` | Override bearer token. Disables the SDK's transparent refresh. |
| `--intake-app NAME` | App name stamped into the chat-completions ingest metadata. |
| `--intake-task NAME` | Task name stamped into the chat-completions ingest metadata (default: `developer-session`). |
| `--intake-session-id ID` | Session id stamped on every ingested request. |

The Intake sink posts live model-call captures to nemo-platform
`/apis/intake/v2/workspaces/{workspace}/ingest/chat-completions`. That endpoint
derives queryable token fields from `response.usage` and queryable cost fields
from top-level `cost_usd`, `cost_input_usd`, `cost_output_usd`, and
`cost_details`. Switchyard emits cost fields only when the served model has a
known pricing entry; `routing_stats_final.json` remains the run-level source
for aggregate routing/model cost estimates. When a session ID is present,
Switchyard also maps the Intake app/task labels into top-level
`evaluation_context.dataset_*` and `evaluation_context.test_case_id` for span
queries while keeping the original labels under `request.switchyard`.

### Transport (server verbs)

| Flag | Purpose |
|---|---|
| `--host HOST` | Host to bind to (default: `0.0.0.0`). |
| `--port PORT` / `-p PORT` | Port to bind to (default: `4000`, or `server.port` from `secrets.json`). |
| `--reload` | Enable uvicorn auto-reload. |
| `--workers N` / `-w N` | Number of uvicorn worker processes (default: `1`, or `$SWITCHYARD_WORKERS`). |

## Resolution waterfalls

### API-key resolution

Most verbs resolve the API key in this order, stopping at the first non-empty value:

1. `--api-key` on the CLI
2. `$NVIDIA_API_KEY`
3. `$OPENAI_API_KEY`
4. `$ANTHROPIC_API_KEY` (verify modes only)
5. `secrets/secrets.json` → first provider section with `api_key` set, with `nvidia` checked first

### Base-URL resolution

1. `--base-url` on the CLI
2. `$NVIDIA_BASE_URL`
3. `$OPENAI_BASE_URL`
4. `secrets/secrets.json` → same section traversal as the API key
5. Default: NVIDIA Inference Hub (`https://inference-api.nvidia.com/v1`)

### `secrets.json` format

```json
{
  "nvidia": {
    "api_key": "nvapi-...",
    "base_url": "https://inference-api.nvidia.com/v1"
  },
  "openai": {
    "api_key": "sk-..."
  },
  "server": {
    "port": 4000
  }
}
```

`secrets/` is gitignored — never commit this file.

## `switchyard serve`

Serve a YAML bundle of model-keyed routes as a long-running proxy. All three inbound formats are registered simultaneously; protocol translation happens inside the chain.

**Synopsis**

```text
switchyard serve [--routing-profiles PATH] [--host HOST] [--port PORT]
                 [--workers N] [--reload] [--inbound FORMAT]
```

**Flags**

| Flag | Source |
|---|---|
| `--routing-profiles PATH` / `-c PATH` | [Routing](#routing). Falls back to the saved path from `configure --routing-profiles PATH`. |
| `--host`, `--port`/`-p`, `--reload`, `--inbound` | [Transport](#transport-server-verbs). |
| `--workers` / `-w` | uvicorn worker count. |

**Notes**

- `serve` always registers `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/responses`, `GET /v1/models`, and `GET /health` — there is no flag to expose a single inbound format only.
- The `--inbound` flag is accepted for compatibility but ignored by `serve`; all three inbound formats are always on.

**Examples**

```bash
# Run a YAML bundle on port 4000
switchyard serve --routing-profiles routes.yaml --port 4000

# Use the bundle previously persisted by `configure --routing-profiles ...`
switchyard configure --routing-profiles routes.yaml
switchyard serve --port 4000

# Multi-worker uvicorn
SWITCHYARD_WORKERS=4 switchyard serve --routing-profiles routes.yaml
```

**Benchmarking proxy overhead**

For proxy-overhead measurements with no upstream LLM call, use a `type: noop` route in the bundle:

```yaml
# bench.yaml
routes:
  bench:
    type: noop
```

```bash
switchyard serve --routing-profiles bench.yaml --port 4000
aiperf profile --model bench --url http://localhost:4000 \
  --endpoint-type chat --streaming --concurrency 10
```

## `switchyard launch claude`

Start a proxy on a free local port, spawn `claude` against it, and tear the proxy down when Claude exits.

**Synopsis**

```text
switchyard launch claude [--model ID | --routing-profiles PATH]
                         [--base-url URL] [--api-key VALUE]
                         [--port PORT] [--timeout SECONDS]
                         [--weak-model ID] [--classifier-model ID]
                         [--profile {general,coding_agent,openclaw}]
                         [--classifier-min-confidence FLOAT]
                         [--enable-intake [INTAKE OVERRIDES]]
                         [--reconfigure] [--dry-run] [--smoke]
                         [--no-tui] [--no-model-discovery]
                         [-- CLAUDE_ARGS...]
```

With no `--model` and no `--routing-profiles`, `launch claude` defaults to **LLM-as-classifier routing** with the validated coding-agent trio (Opus 4.7 + Nemotron-3 Super + DeepSeek V4 Flash classifier). See [LLM-as-classifier routing](#llm-as-classifier-routing-launchers-only).

**Flags**

| Flag | Source |
|---|---|
| `--model`, `--routing-profiles` | [Routing](#routing). Neither is required — omit both for the LLM-as-classifier default. Either flag opts out of LLM-as-classifier mode. |
| `--api-key`, `--base-url` | [Credentials](#credentials-and-endpoint). |
| `--weak-model`, `--classifier-model`, `--profile`, `--classifier-min-confidence` | [LLM-as-classifier routing](#llm-as-classifier-routing-launchers-only) — override individual tiers of the default trio. |
| `--enable-intake` and overrides | [Intake sink](#intake-sink-launchers-only). |
| `--port PORT` | Proxy port (default: auto-pick free port). |
| `--timeout SECONDS` | Request timeout for the backend LLM client. |
| `--reconfigure` | Run Claude setup before launching, even if defaults already exist. |
| `--dry-run` | Print resolved launch settings without starting the proxy or Claude. |
| `--smoke` | Smoke-test mode. Start the proxy, run one `claude -p "<smoke>" --max-turns 1` round-trip, assert exit `0`, and exit. Replaces the old `switchyard verify claude` subcommand. Uses the primary tier model; routing-profile / LLM-as-classifier complexity is ignored for the smoke step. |
| `--no-tui` | First-run setup: use plain prompts instead of the TUI selector. |
| `--no-model-discovery` | First-run setup: skip `GET /models` and type the model manually. |
| `CLAUDE_ARGS` | Anything after `--` is forwarded verbatim to `claude`. |

**Env vars set on the spawned `claude` process**

- `ANTHROPIC_BASE_URL` — pointed at the local proxy
- `ANTHROPIC_AUTH_TOKEN` — the resolved API key
- `ANTHROPIC_MODEL` and `ANTHROPIC_SMALL_FAST_MODEL` — pre-selected so Claude's `/model` picker shows your model

**Examples**

```bash
# Default — LLM-as-classifier routing with the validated coding-agent trio
switchyard launch claude

# Single-model passthrough (opts out of LLM-as-classifier routing)
switchyard launch claude --model nvidia/moonshotai/kimi-k2.5

# Use a routing bundle (opts out of LLM-as-classifier routing)
switchyard launch claude --routing-profiles ~/.config/switchyard/profiles.yaml

# Override the weak tier of the LLM-as-classifier default
switchyard launch claude --weak-model nvidia/moonshotai/kimi-k2.5

# Plan-execute: strong planner + weak executor (via a YAML bundle)
switchyard launch claude --routing-profiles plan-execute.yaml

# One-shot smoke test (replaces the old `switchyard verify claude`)
switchyard launch claude --smoke --model nvidia/moonshotai/kimi-k2.5

# Forward args to the underlying claude binary
switchyard launch claude --model openai/openai/gpt-5.2 -- --version
```

## `switchyard launch codex`

Same shape as `launch claude`, for OpenAI Codex CLI. Codex talks to the proxy via the OpenAI Responses API (`/v1/responses`); the chain translates that to Chat Completions for the upstream backend.

**Synopsis**

```text
switchyard launch codex [--model ID | --routing-profiles PATH]
                        [--base-url URL] [--api-key VALUE]
                        [--port PORT] [--timeout SECONDS]
                        [--weak-model ID] [--classifier-model ID]
                        [--profile {general,coding_agent,openclaw}]
                        [--classifier-min-confidence FLOAT]
                        [--enable-intake [INTAKE OVERRIDES]]
                        [--reconfigure] [--dry-run] [--smoke]
                        [--no-tui] [--no-model-discovery]
                        [-- CODEX_ARGS...]
```

The flag set is identical to [`launch claude`](#switchyard-launch-claude), including the LLM-as-classifier default when no `--model` or `--routing-profiles` is given. `CODEX_ARGS` are forwarded verbatim to `codex`.

**Provider override on the spawned `codex` process**

`launch codex` injects a transient `switchyard` provider into Codex via repeated `-c` flags. No edits to `~/.codex/config.toml` are required.

**Examples**

```bash
switchyard launch codex                                         # LLM-as-classifier default
switchyard launch codex --model openai/openai/gpt-5.2
switchyard launch codex --routing-profiles plan-execute.yaml    # plan-execute via YAML bundle
switchyard launch codex --smoke --model nvidia/moonshotai/kimi-k2.5
switchyard launch codex --model openai/openai/gpt-5.2 -- exec "explain this file"
```

## `switchyard launch openclaw`

For [OpenClaw](https://github.com/openclaw/openclaw). OpenClaw talks to the proxy via OpenAI Chat Completions (`/v1/chat/completions`); the chain translates as needed for the upstream backend. Like `launch claude` / `launch codex`, `launch openclaw` defaults to LLM-as-classifier routing when no `--model` or `--routing-profiles` is given; either flag opts out.

**Synopsis**

```text
switchyard launch openclaw [--model ID | --routing-profiles PATH]
                           [--base-url URL] [--api-key VALUE]
                           [--port PORT] [--timeout SECONDS]
                           [--weak-model ID] [--classifier-model ID]
                           [--profile {general,coding_agent,openclaw}]
                           [--classifier-min-confidence FLOAT]
                           [--enable-intake [INTAKE OVERRIDES]]
                           [--reconfigure] [--dry-run] [--smoke]
                           [--no-tui] [--no-model-discovery]
                           [-- OPENCLAW_ARGS...]
```

The launcher spawns `openclaw chat` (alias for `openclaw tui --local`) — OpenClaw's interactive local terminal UI bound to the embedded agent runtime. `OPENCLAW_ARGS` are forwarded after `chat`, so pass `chat`-compatible flags (`--message`, `--thinking`, `--session`, etc.). `openclaw agent` is a non-interactive one-shot turn and is used only by the `--smoke` path.

**Provider override on the spawned `openclaw` process**

`launch openclaw` writes a transient `openclaw.json` to a temporary directory and points OpenClaw at it via `OPENCLAW_STATE_DIR` / `OPENCLAW_HOME` / `OPENCLAW_CONFIG_PATH`. The transient config declares a `models.providers.switchyard` block with `api: "openai-completions"`, `baseUrl` pointing at the proxy, and `apiKey: "${SWITCHYARD_API_KEY}"` (the launcher sets `SWITCHYARD_API_KEY=switchyard` — opaque placeholder, the proxy ignores inbound auth). The user's real `~/.openclaw/` (sessions, channels, plugins) is **untouched** for the duration of the launch.

The tempdir is removed when `openclaw` exits, including on Ctrl-C.

**Examples**

```bash
switchyard launch openclaw                                      # LLM-as-classifier default
switchyard launch openclaw --model openai/openai/gpt-5.2
switchyard launch openclaw --routing-profiles plan-execute.yaml # plan-execute via YAML bundle
switchyard launch openclaw --smoke --model nvidia/moonshotai/kimi-k2.5
switchyard launch openclaw --model openai/openai/gpt-5.2 -- --message "Hello"
```

## `switchyard configure`

Persist user-level Switchyard defaults under `~/.config/switchyard/`. Credentials are stored separately from non-secret config, with owner-only file permissions.

**Synopsis**

```text
switchyard configure [--show [--check] [--json] | --reset | --list-models]
                     [--target {all,provider,claude,codex,openclaw}]
                     [--query SUBSTRING] [--limit N]
                     [--provider ID]
                     [--base-url URL] [--api-key VALUE]
                     [--claude-model ID]   [--claude-base-url URL]   [--claude-api-key VALUE]
                     [--codex-model ID]    [--codex-base-url URL]    [--codex-api-key VALUE]
                     [--openclaw-model ID] [--openclaw-base-url URL] [--openclaw-api-key VALUE]
                     [--routing-profiles PATH]
                     [--no-model-discovery] [--no-tui]
```

**Modes (mutually exclusive)**

| Flag | What it does |
|---|---|
| _(none)_ | Interactive setup. Prompts for any missing default; runs the model-discovery TUI unless `--no-model-discovery`. |
| `--show` | Print the redacted saved config plus a resolution snapshot: resolved provider, base URL, API-key source, saved Claude / Codex defaults, routing-profile summary, and paths to the `claude` and `codex` harness binaries. Pair with `--check` for a live `GET /models` probe, or `--json` to emit only the raw redacted JSON snapshot. |
| `--reset` | Delete persisted user config and credentials. |
| `--list-models` | Fetch `GET /models` from the resolved provider and print a ranked, searchable list. Pair with `--target {claude,codex}` for launcher-targeted ranking, `--query` to filter by substring, `--limit` to cap results. |

**Configuration knobs**

| Flag | Purpose |
|---|---|
| `--target` | For setup: which defaults to write (`all` (default), `provider`, `claude`, `codex`, or `openclaw`). For `--list-models`: ranking target (`all`, `claude`, `codex`, or `openclaw`; `provider` is accepted and treated as `all`). |
| `--provider`, `--base-url`, `--api-key` | Provider-level defaults applied to every launcher. Also act as one-off overrides for `--show` (changes the row that's used to resolve "base URL source" and "API key source") and for the `--list-models` discovery call. |
| `--claude-*` / `--codex-*` / `--openclaw-*` | Per-launcher overrides on top of the provider defaults. |
| `--routing-profiles PATH` | Parse the YAML at `PATH` and store the parsed bundle inline in `~/.config/switchyard/config.json`. Subsequent `serve` and `launch` runs use this when no `--routing-profiles` is on the CLI. Pass an empty string to clear. |
| `--query` / `-q SUBSTRING` | With `--list-models`, case-insensitive substring filter. |
| `--limit N` | With `--list-models`, cap on the number of models printed (default: 50; pass `0` for unlimited). |
| `--no-model-discovery` | Skip `GET /models` and rely on explicit or existing model values during interactive setup. |
| `--no-tui` | Use plain text prompts instead of the TUI selector. |
| `--check` | With `--show`, call `GET /models` against the resolved provider and report pass/fail in the output. |

**Examples**

```bash
# First-run interactive setup
switchyard configure

# Save a routing bundle as the default for serve + launchers
switchyard configure --routing-profiles routes.yaml

# Inspect what's stored — plus resolved provider / key source / harness paths
switchyard configure --show

# Inspect plus live GET /models probe
switchyard configure --show --check

# Raw redacted JSON, e.g. for tooling
switchyard configure --show --json

# One-off override for a probe (without persisting anything)
switchyard configure --show --provider openai --base-url https://api.openai.com/v1 --check

# Browse the backend's models
switchyard configure --list-models --target claude --query kimi
switchyard configure --list-models --limit 0 --provider nvidia

# Set just the Claude default model non-interactively
switchyard configure --target claude --claude-model nvidia/moonshotai/kimi-k2.5 --no-tui

# Wipe everything
switchyard configure --reset
```

## `switchyard verify`

Sequenced pass/fail checklist that confirms a Switchyard install works end-to-end against a real backend, without spawning a harness binary. Fast (~1–3s on a healthy stack); suitable for K8s readiness probes and pre-deployment smoke tests.

For harness-driven smoke tests (proxy + spawn `claude` / `codex` / `openclaw` once with a fixed prompt), use [`launch claude --smoke`](#switchyard-launch-claude) / [`launch codex --smoke`](#switchyard-launch-codex) / [`launch openclaw --smoke`](#switchyard-launch-openclaw) instead.

**Synopsis**

```text
switchyard verify [--model ID] [--base-url URL] [--api-key VALUE]
                  [--port PORT] [--timeout SECONDS]
```

**Default model**

`openai/openai/gpt-5.2`. Matches the offline production-test default so a user with `secrets/secrets.json` wired up can run `switchyard verify` with no arguments and get a meaningful pass/fail.

**Checklist**

1. Resolve credentials (CLI → env → `secrets.json`).
2. Reach the backend via `GET /models`.
3. Probe `/v1/messages` support (informational; informs `BackendFormat.AUTO`).
4. Start a proxy on a free port.
5. Round-trip a chat completion through the chain.
6. Tear the proxy down.

**Exit codes**

- `0` — every step passed.
- Non-zero — first failing step; the error message names the source it tried and what to fix.

**Examples**

```bash
switchyard verify
switchyard verify --model openai/openai/gpt-5.2
switchyard verify --api-key sk-... --base-url https://api.openai.com/v1
```

## Environment variables

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY`, `NVIDIA_API_KEY`, `ANTHROPIC_API_KEY` | Backend credentials. Resolved in this order on most verbs (`ANTHROPIC_API_KEY` is only consulted by `verify`). |
| `OPENAI_BASE_URL`, `NVIDIA_BASE_URL` | Backend base URL overrides. |
| `SWITCHYARD_WORKERS` | Default uvicorn worker count for `serve`. |
| `SWITCHYARD_TELEMETRY_OPT_OUT` | Disable the `X-Switchyard-Version` telemetry header on outbound calls. `NEMO_SWITCHYARD_TELEMETRY_OPT_OUT` is honored for backwards compatibility. |
| `SWITCHYARD_INTAKE_BASE_URL`, `SWITCHYARD_INTAKE_WORKSPACE`, `SWITCHYARD_INTAKE_API_KEY`, `SWITCHYARD_INTAKE_APP`, `SWITCHYARD_INTAKE_TASK`, `SWITCHYARD_SESSION_ID` | Intake-sink overrides; preferred over the corresponding CLI flags in CI / headless runs. |
| `NMP_ACCESS_TOKEN` | Fallback bearer token for the intake sink when the NMP SDK config is not present. |

## See also

- [Getting Started](GETTING_STARTED.md) — install Switchyard and run your first request.
- [Architecture](ARCHITECTURE.md) — the four-role chain and how protocol translation works internally.
