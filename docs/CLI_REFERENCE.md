# CLI Reference

This page is the canonical reference for every `switchyard` subcommand. It mirrors the output of `switchyard --help` and `switchyard <verb> --help` — if you spot drift, file a docs ticket. Tutorials and recipes live in [Getting Started](GETTING_STARTED.md) and [Claude Code Routing](claude_code_routing.md); this page is reference material only.

## Verbs at a glance

| Verb | Audience | What it does |
|---|---|---|
| [`serve`](#switchyard-serve) | Ops | Long-running proxy server. Loads a YAML routing bundle and exposes all three inbound formats (OpenAI Chat Completions, Anthropic Messages, OpenAI Responses) on one port. |
| [`launch claude`](#switchyard-launch-claude) | Dev | Spawns Claude Code against a local proxy. Auto-picks a free port, sets `ANTHROPIC_*` env vars, tears the proxy down when Claude exits. |
| [`launch codex`](#switchyard-launch-codex) | Dev | Same shape for OpenAI Codex CLI; injects a transient `switchyard` provider via repeated `-c` flags. |
| [`configure`](#switchyard-configure) | Both | Persists user-level defaults under `~/.config/switchyard/` (provider credentials, per-launcher model defaults, saved routing-profile path). |
| [`status`](#switchyard-status) | Both | Prints saved defaults, resolved provider, API-key source, and harness binary paths. Optional live `GET /models` probe. |
| [`models`](#switchyard-models) | Dev | Lists and searches models from the configured backend, with ranking targeted at `claude` or `codex`. |
| [`verify proxy`](#switchyard-verify-proxy) | Ops | Sequenced pass/fail checklist for proxy + backend only. K8s readiness probe / CI install gate. No harness binary required. |
| [`verify claude`](#switchyard-verify-claude) | Dev | `verify proxy` plus a one-shot `claude -p "<smoke>" --max-turns 1` round-trip. |
| [`verify codex`](#switchyard-verify-codex) | Dev | `verify proxy` plus a one-shot `codex exec "<smoke>"` round-trip. |
| [`noop`](#switchyard-noop) | Ops | Proxy with a fixed-response backend (no real LLM call). For benchmarking proxy overhead in isolation. |

## Cross-cutting flag families

Most flags appear on more than one verb. Definitions live here so the per-verb sections can stay short.

### Credentials and endpoint

| Flag | Purpose |
|---|---|
| `--api-key VALUE` | API key for the backend. Resolves through the [API-key waterfall](#api-key-resolution). |
| `--base-url URL` | Backend base URL. Resolves through the [base-URL waterfall](#base-url-resolution). |
| `--provider ID` | Provider id for saved configuration (default: `nvidia`). Used by `configure`, `status`, and `models`. |

### Routing

Routing policies that used to be standalone CLI verbs (`passthrough`, `random-routing`, `routellm`, `latency-service`) live in routing-profile YAML files. Two flags drive routing on `serve` and the launchers:

| Flag | Purpose |
|---|---|
| `--model ID` | Single-model passthrough. Every request is rewritten to `model=ID` and forwarded to `--base-url`. |
| `--routing-profiles PATH` | Path to a routing-profile YAML bundle. Each entry under `routes:` builds its own chain (`passthrough`, `random_routing`, `routellm`, `latency_service`, or `noop`). Falls back to the path persisted by `configure --routing-profiles PATH` when omitted. |

On the launchers, the two flags are alternative entry points: pass `--model` for single-model use, `--routing-profiles` for a YAML bundle. The first YAML route becomes the initial launcher model when `--model` is omitted.

### Deterministic routing (launchers only)

Opt the launcher into LLM-classifier deterministic routing — a per-request classifier picks strong vs. weak instead of a coin flip.

| Flag | Purpose |
|---|---|
| `--deterministic` | Enable the LLM-classifier router. Defaults to the validated TB-Lite coding-agent trio. Mutually exclusive with `--routing-profiles`. |
| `--weak-model ID` | Override the weak-tier model id (default: `nvidia/deepseek-ai/evals-deepseek-v4-pro`). |
| `--classifier-model ID` | Override the classifier LLM (default: `nvidia/deepseek-ai/deepseek-v4-flash`). |
| `--profile NAME` | Classifier profile: `general`, `coding_agent` (default), or `openclaw`. |
| `--classifier-min-confidence FLOAT` | Tier-selector confidence floor in `[0.0, 1.0]`. Below this, fall back to the strong tier. Default `0.0`. |

### Intake sink (launchers only)

Wire intake logging into both the in-process proxy and the spawned client.

| Flag | Purpose |
|---|---|
| `--enable-intake` | Enable the Intake sink. Defaults to NMP SDK credentials (`nmp auth login` once). |
| `--intake-base-url URL` | Override intake base URL. |
| `--intake-workspace NAME` | Override workspace for intake entries. |
| `--intake-api-key VALUE` | Override bearer token. Disables the SDK's transparent refresh. |
| `--intake-app NAME` | App name for entry context. |
| `--intake-task NAME` | Task name for entry context (default: `developer-session`). |
| `--intake-session-id ID` | Session id stamped on every entry. |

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
5. Default: NVIDIA Inference Hub (`https://integrate.api.nvidia.com/v1`)

### `secrets.json` format

```json
{
  "nvidia": {
    "api_key": "nvapi-...",
    "base_url": "https://integrate.api.nvidia.com/v1"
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

## `switchyard launch claude`

Start a proxy on a free local port, spawn `claude` against it, and tear the proxy down when Claude exits.

**Synopsis**

```text
switchyard launch claude (--model ID | --routing-profiles PATH)
                         [--base-url URL] [--api-key VALUE]
                         [--port PORT] [--timeout SECONDS]
                         [--deterministic [DETERMINISTIC OVERRIDES]]
                         [--enable-intake [INTAKE OVERRIDES]]
                         [--reconfigure] [--dry-run]
                         [--no-tui] [--no-model-discovery]
                         [-- CLAUDE_ARGS...]
```

**Flags**

| Flag | Source |
|---|---|
| `--model`, `--routing-profiles` | [Routing](#routing). One of the two is required (model falls back to the value persisted by `configure`). |
| `--api-key`, `--base-url` | [Credentials](#credentials-and-endpoint). |
| `--deterministic` and overrides | [Deterministic routing](#deterministic-routing-launchers-only). |
| `--enable-intake` and overrides | [Intake sink](#intake-sink-launchers-only). |
| `--port PORT` | Proxy port (default: auto-pick free port). |
| `--timeout SECONDS` | Request timeout for the backend LLM client. |
| `--reconfigure` | Run Claude setup before launching, even if defaults already exist. |
| `--dry-run` | Print resolved launch settings without starting the proxy or Claude. |
| `--no-tui` | First-run setup: use plain prompts instead of the TUI selector. |
| `--no-model-discovery` | First-run setup: skip `GET /models` and type the model manually. |
| `CLAUDE_ARGS` | Anything after `--` is forwarded verbatim to `claude`. |

**Env vars set on the spawned `claude` process**

- `ANTHROPIC_BASE_URL` — pointed at the local proxy
- `ANTHROPIC_AUTH_TOKEN` — the resolved API key
- `ANTHROPIC_MODEL` and `ANTHROPIC_SMALL_FAST_MODEL` — pre-selected so Claude's `/model` picker shows your model

**Examples**

```bash
# Single-model passthrough
switchyard launch claude --model nvidia/moonshotai/kimi-k2.5

# Use a routing bundle
switchyard launch claude --routing-profiles ~/.config/switchyard/profiles.yaml

# Deterministic strong/weak routing for coding tasks
switchyard launch claude --deterministic

# Forward args to the underlying claude binary
switchyard launch claude --model openai/openai/gpt-5.2 -- --version
```

## `switchyard launch codex`

Same shape as `launch claude`, for OpenAI Codex CLI. Codex talks to the proxy via the OpenAI Responses API (`/v1/responses`); the chain translates that to Chat Completions for the upstream backend.

**Synopsis**

```text
switchyard launch codex (--model ID | --routing-profiles PATH)
                        [--base-url URL] [--api-key VALUE]
                        [--port PORT] [--timeout SECONDS]
                        [--deterministic [DETERMINISTIC OVERRIDES]]
                        [--enable-intake [INTAKE OVERRIDES]]
                        [--reconfigure] [--dry-run]
                        [--no-tui] [--no-model-discovery]
                        [-- CODEX_ARGS...]
```

The flag set is identical to [`launch claude`](#switchyard-launch-claude). `CODEX_ARGS` are forwarded verbatim to `codex`.

**Provider override on the spawned `codex` process**

`launch codex` injects a transient `switchyard` provider into Codex via repeated `-c` flags. No edits to `~/.codex/config.toml` are required.

**Examples**

```bash
switchyard launch codex --model openai/openai/gpt-5.2
switchyard launch codex --deterministic
switchyard launch codex --model openai/openai/gpt-5.2 -- exec "explain this file"
```

## `switchyard configure`

Persist user-level Switchyard defaults under `~/.config/switchyard/`. Credentials are stored separately from non-secret config, with owner-only file permissions.

**Synopsis**

```text
switchyard configure [--show | --reset]
                     [--target {all,provider,claude,codex}]
                     [--provider ID]
                     [--base-url URL] [--api-key VALUE]
                     [--claude-model ID] [--claude-base-url URL] [--claude-api-key VALUE]
                     [--codex-model ID]  [--codex-base-url URL]  [--codex-api-key VALUE]
                     [--routing-profiles PATH]
                     [--no-model-discovery] [--no-tui] [--json]
```

**Modes (mutually exclusive)**

| Flag | What it does |
|---|---|
| _(none)_ | Interactive setup. Prompts for any missing default; runs the model-discovery TUI unless `--no-model-discovery`. |
| `--show` | Print the current config with API keys redacted. Pair with `--json` for raw JSON output. |
| `--reset` | Delete persisted user config and credentials. |

**Configuration knobs**

| Flag | Purpose |
|---|---|
| `--target` | Which defaults to write: `all` (default), `provider`, `claude`, or `codex`. |
| `--provider`, `--base-url`, `--api-key` | Provider-level defaults applied to every launcher. |
| `--claude-*` / `--codex-*` | Per-launcher overrides on top of the provider defaults. |
| `--routing-profiles PATH` | Parse the YAML at `PATH` and store the parsed bundle inline in `~/.config/switchyard/config.json`. Subsequent `serve` and `launch` runs use this when no `--routing-profiles` is on the CLI. Pass an empty string to clear. |
| `--no-model-discovery` | Skip `GET /models` and rely on explicit or existing model values. |
| `--no-tui` | Use plain text prompts instead of the TUI selector. |

**Examples**

```bash
# First-run interactive setup
switchyard configure

# Save a routing bundle as the default for serve + launchers
switchyard configure --routing-profiles routes.yaml

# Inspect what's stored
switchyard configure --show
switchyard configure --show --json

# Set just the Claude default model non-interactively
switchyard configure --target claude --claude-model nvidia/moonshotai/kimi-k2.5 --no-tui

# Wipe everything
switchyard configure --reset
```

## `switchyard status`

Print a snapshot of the current launcher configuration without writing anything.

**Synopsis**

```text
switchyard status [--provider ID] [--base-url URL] [--api-key VALUE] [--check]
```

**Flags**

| Flag | Purpose |
|---|---|
| `--provider`, `--base-url`, `--api-key` | One-off overrides applied before resolution. |
| `--check` | Also call `GET /models` against the resolved provider and report pass/fail. |

**Output includes**

- Resolved provider id, base URL, and the source of the API key (CLI / env var / secrets section).
- Saved Claude / Codex model defaults (with endpoint and key overrides if set).
- Saved routing-profiles bundle summary (or "none").
- Paths to the `claude` and `codex` binaries on `PATH` or known fallback locations.

**Examples**

```bash
switchyard status
switchyard status --check
switchyard status --provider openai --base-url https://api.openai.com/v1
```

## `switchyard models`

List and search models from the configured backend's `GET /models`, with ranking targeted at a launcher.

**Synopsis**

```text
switchyard models [--target {all,claude,codex}]
                  [--query SUBSTRING] [--limit N]
                  [--provider ID] [--base-url URL] [--api-key VALUE]
```

**Flags**

| Flag | Purpose |
|---|---|
| `--target` | Ranking target: `all` (default), `claude`, or `codex`. Uses the same ranking as first-run setup. |
| `--query` / `-q` | Case-insensitive substring filter. |
| `--limit N` | Maximum models to print; set `0` for no limit (default: `50`). |
| `--provider`, `--base-url`, `--api-key` | One-off overrides applied before resolution. |

**Examples**

```bash
switchyard models --target claude --query kimi
switchyard models --limit 0 --provider nvidia
```

## `switchyard verify proxy`

Sequenced pass/fail checklist that confirms a Switchyard install works end-to-end against a real backend, without spawning a harness binary. Fast (~1–3s on a healthy stack); suitable for K8s readiness probes and pre-deployment smoke tests.

**Synopsis**

```text
switchyard verify proxy [--model ID] [--base-url URL] [--api-key VALUE]
                        [--port PORT] [--timeout SECONDS]
```

**Default model**

`openai/openai/gpt-5.2`. Matches the offline production-test default so a user with `secrets/secrets.json` wired up can run `switchyard verify proxy` with no arguments and get a meaningful pass/fail.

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
switchyard verify proxy
switchyard verify proxy --model openai/openai/gpt-5.2
switchyard verify proxy --api-key sk-... --base-url https://api.openai.com/v1
```

## `switchyard verify claude`

`verify proxy` plus a real `claude` round-trip.

**Synopsis**

```text
switchyard verify claude [--model ID] [--base-url URL] [--api-key VALUE]
                         [--port PORT] [--timeout SECONDS]
```

**Adds these steps on top of [`verify proxy`](#switchyard-verify-proxy)**

- Locate the `claude` binary on `PATH` or fallback paths.
- Spawn `claude -p "<smoke prompt>" --max-turns 1` against the proxy with the same env-var contract `launch claude` uses.
- Validate exit `0` and non-empty stdout.

**Requires** `claude` to be installed. Install it via the official Anthropic instructions.

## `switchyard verify codex`

`verify proxy` plus a real `codex` round-trip. Skips the `/v1/messages` probe step (Codex always uses the OpenAI translation chain).

**Synopsis**

```text
switchyard verify codex [--model ID] [--base-url URL] [--api-key VALUE]
                        [--port PORT] [--timeout SECONDS]
```

**Adds these steps on top of [`verify proxy`](#switchyard-verify-proxy)**

- Locate the `codex` binary on `PATH` or fallback paths.
- Spawn `codex exec "<smoke prompt>"` against the proxy with the same six `-c` provider overrides `launch codex` uses.
- Validate exit `0` and non-empty stdout.

**Requires** `codex` to be installed (`npm install -g @openai/codex`).

## `switchyard noop`

Run the proxy with a fixed-response backend that returns a minimal payload for every request without making any real LLM call. Use this to measure the proxy's own overhead (latency, throughput) in isolation from backend variability.

**Synopsis**

```text
switchyard noop [--host HOST] [--port PORT] [--workers N] [--reload]
```

**Flags**

Only the [Transport](#transport-server-verbs) family. All three inbound formats are registered.

**Example**

```bash
switchyard noop --port 4000

# Bench against it with aiperf
aiperf profile --model noop --url http://localhost:4000 \
  --endpoint-type chat --streaming --concurrency 10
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
- [Claude Code Routing](claude_code_routing.md) — deep dive on routing Claude Code traffic, including the deterministic LLM-classifier router.
- [Architecture](ARCHITECTURE.md) — the four-role chain and how protocol translation works internally.
