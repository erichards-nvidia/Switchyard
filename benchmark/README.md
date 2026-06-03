<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Harbor Baselines

This directory contains the canonical Switchyard Harbor baseline flow:

1. Install the repo and Harbor dev dependency with `uv`.
2. Apply the repo's Harbor patch to the local uv environment.
3. Generate a local TB Lite dataset with prebaked agents and proxy wiring.
4. Run `benchmark/run-baseline.sh`.

The runner writes a per-run manifest before launch, captures server and Harbor logs, copies the
routing profile when one is used, copies the generated dataset manifest into the run directory, and
finalizes outcomes after Harbor exits. Passing `--routing-profiles` starts Switchyard; omitting it
fully disables Switchyard and points Harbor directly at the upstream provider.

## Prerequisites

From the repo root:

```bash
uv sync
```

You also need Docker with Compose support, because baseline runs launch task containers and use the
generated benchmark proxy topology. Runs with `--routing-profiles` also start Switchyard inside
Docker.

Set the provider key needed by the upstream provider. Direct runs default to NVIDIA:

```bash
export NVIDIA_API_KEY="..."
```

Harbor is installed as a dev dependency. Check that the CLI resolves from the uv environment:

```bash
uv run --no-sync harbor --help
```

## Apply The Harbor Patch

`run-baseline.sh` has a blanket preflight check for the current patch file. It reverse-checks the
exact diff against the installed Harbor tree, so stale or partial patch applications fail before
launching Harbor. Apply the patch to the current uv environment:

```bash
REPO_ROOT="$(git rev-parse --show-toplevel)"
HARBOR_SITE="$(
  cd "$REPO_ROOT"
  uv run --no-sync python - <<'PY'
import sysconfig

print(sysconfig.get_paths()["purelib"])
PY
)"

cd "$HARBOR_SITE"
patch -p1 < "$REPO_ROOT/benchmark/patches/harbor-agent-patches.diff"
```

Reapply this after recreating the virtualenv, reinstalling Harbor, or running a forced dependency
reinstall.

## Generate The TB Lite Dataset

The generated dataset is local build output and is not committed. This command downloads and exports
`openthoughts-tblite@2.0`, prebakes pinned agent versions into each task image, injects the
benchmark proxy, and writes `switchyard_dataset_manifest.json`:

```bash
uv run --no-sync python benchmark/prepare_harbor_dataset.py --overwrite
```

Default output:

```text
benchmark/datasets/openthoughts-tblite-closed-book
```

To reuse an already exported Harbor dataset instead of downloading again:

```bash
uv run --no-sync python benchmark/prepare_harbor_dataset.py \
  --source-dir /path/to/exported/openthoughts-tblite \
  --overwrite
```

The pinned versions live in `benchmark/agent-versions.env`.

## Add Another Harbor Dataset

`prepare_harbor_dataset.py` is a repo-local dataset rewriter, not a published Harbor adapter. It can
prepare another Harbor dataset if the exported dataset uses the same basic shape as TB Lite: task
directories with `task.toml`, plus an optional `environment/Dockerfile` and
`environment/docker-compose.yaml`.

To download and rewrite another registry dataset:

```bash
uv run --no-sync python benchmark/prepare_harbor_dataset.py \
  --source-dataset terminal-bench@2.0 \
  --output-dir benchmark/datasets/terminal-bench-closed-book \
  --overwrite
```

To rewrite an already exported dataset:

```bash
uv run --no-sync python benchmark/prepare_harbor_dataset.py \
  --source-dataset terminal-bench@2.0 \
  --source-dir /path/to/exported/terminal-bench \
  --output-dir benchmark/datasets/terminal-bench-closed-book \
  --overwrite
```

After that, pass the generated directory to the runner:

```bash
bash benchmark/run-baseline.sh \
  --harbor-path benchmark/datasets/terminal-bench-closed-book \
  --routing-profiles benchmark/routing-profiles/tb-lite-single-gpt-5-5.yaml \
  --model tb-lite-single-gpt-5-5 \
  --agent codex \
  --n-tasks 1 \
  --n-concurrent 1 \
  --max-retries 0
```

Use a routing profile and `--model` that match the route label you want Harbor agents to call.
`--route-model` remains accepted as a deprecated alias for older scripts.

The rewriter makes these Dockerfile changes for every task:

- If `task.toml` has `[environment].docker_image`, it creates `environment/Dockerfile` with
  `FROM <original image>`, adds `USER root`, injects the pinned agent install layer, and removes
  `docker_image` from `task.toml`.
- If the task already has `environment/Dockerfile`, it appends the pinned agent install layer to that
  Dockerfile.
- If neither exists, it creates a minimal `environment/Dockerfile` starting from `ubuntu:22.04`.

The injected layer installs the pinned Node, Claude Code, Codex, and OpenCode versions from
`benchmark/agent-versions.env`, then runs `claude --version`, `codex --version`, and
`opencode --version` during image build. The base image must support `apt-get`, `apk`, or `yum`, or
already provide `curl`, `tar`, and `gzip`. It must be `x86_64/amd64` or `aarch64/arm64`.

For non-TB datasets, inspect the generated Dockerfiles before a full run:

```bash
rg -n "SWITCHYARD_PREBAKED_AGENT_VERSIONS|npm install -g|USER " \
  benchmark/datasets/terminal-bench-closed-book
```

If an original Dockerfile switches to a non-root user before the end, the appended install layer may
not have permission to install global tools. Move that `USER` line after the injected layer, or add a
root install block and restore the intended task user afterwards.

The rewriter also injects benchmark Compose wiring:

- All task services except `proxy` are moved onto the internal-only `agent-internal` network.
- `network_mode` is removed from task services so they cannot bypass the proxy.
- The `main` service receives `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, and proxy CA environment.
  A generated entrypoint installs the proxy CA into the system trust store before agent commands
  run, so Codex, Node-based agents, Python clients, curl, and git can all validate proxied TLS.
  It expects `/etc/proxy-ca/ca-cert.pem` from the proxy CA volume and fails fast if the mount is
  missing.
- A `proxy` service is added with access to both `agent-internal` and the external Switchyard
  network.
- `switchyard_dataset_manifest.json` records task digests, agent version pins, and proxy metadata.

Before reporting numbers for a new dataset, run at least one task with `--n-tasks 1`, inspect
`server.log`, `harbor.log`, and the task's `agent/trajectory.json`, then confirm the generated
dataset manifest was copied into the run directory. For Switchyard runs, also inspect
`routing_stats_final.json`.

## Run A Direct-Upstream Smoke Test

Omit `--routing-profiles` to fully disable Switchyard. The runner still creates the benchmark
Docker network for the generated proxy sidecar, but Harbor sends model calls straight to the
upstream API. Direct NVIDIA runs use `NVIDIA_API_KEY` and
`${NVIDIA_BASE_URL:-https://inference-api.nvidia.com/v1}` by default:

```bash
bash benchmark/run-baseline.sh \
  --harbor-path benchmark/datasets/openthoughts-tblite-closed-book \
  --model openai/openai/gpt-5.5 \
  --agent codex \
  --reasoning-effort xhigh \
  --n-tasks 1 \
  --n-concurrent 1 \
  --max-retries 0
```

For another OpenAI-compatible upstream, pass `--upstream-base-url` and
`--upstream-api-key-env`. Claude Code direct runs require an Anthropic-compatible upstream because
Switchyard translation is disabled.

## Run A Switchyard Smoke Test

Codex against the single GPT 5.5 routing profile:

```bash
bash benchmark/run-baseline.sh \
  --harbor-path benchmark/datasets/openthoughts-tblite-closed-book \
  --routing-profiles benchmark/routing-profiles/tb-lite-single-gpt-5-5.yaml \
  --model tb-lite-single-gpt-5-5 \
  --agent codex \
  --reasoning-effort xhigh \
  --n-tasks 1 \
  --n-concurrent 1 \
  --max-retries 0
```

Claude Code against the single Opus 4.7 routing profile:

```bash
bash benchmark/run-baseline.sh \
  --harbor-path benchmark/datasets/openthoughts-tblite-closed-book \
  --routing-profiles benchmark/routing-profiles/tb-lite-single-opus-4-7.yaml \
  --model tb-lite-single-opus-4-7 \
  --agent claude-code \
  --reasoning-effort high \
  --n-tasks 1 \
  --n-concurrent 1 \
  --max-retries 0
```

By default, the runner starts in the background and prints the PID, log path, and kill command. Add
`--foreground` while debugging.

## Book Modes

Both book modes use the same generated `--harbor-path` dataset, prebaked agent images, and proxy
sidecar topology. Switchyard is Dockerized only when `--routing-profiles` is provided.

Closed-book mode is the default:

```bash
bash benchmark/run-baseline.sh \
  --harbor-path benchmark/datasets/openthoughts-tblite-closed-book \
  --routing-profiles benchmark/routing-profiles/tb-lite-single-gpt-5-5.yaml \
  --model tb-lite-single-gpt-5-5 \
  --agent codex \
  --n-tasks 1
```

In closed-book mode, the proxy allows Switchyard/model traffic, blocks public cheat sources such as
`raw.githubusercontent.com`, strips hosted web/search/code tools from model API payloads, and adds
agent-specific web-disable settings where supported.

Open-book mode keeps the same proxy path but broadens egress:

```bash
bash benchmark/run-baseline.sh \
  --book-mode open \
  --harbor-path benchmark/datasets/openthoughts-tblite-closed-book \
  --routing-profiles benchmark/routing-profiles/tb-lite-single-gpt-5-5.yaml \
  --model tb-lite-single-gpt-5-5 \
  --agent codex \
  --n-tasks 1
```

Use open-book mode only when the evaluation intentionally allows internet access. The manifest
records the mode, the local dataset digest, any copied routing profile, proxy metadata, upstream
base URL for direct runs, and agent version pins in both modes.

## Run Full TB Lite

Codex with xhigh reasoning:

```bash
bash benchmark/run-baseline.sh \
  --harbor-path benchmark/datasets/openthoughts-tblite-closed-book \
  --routing-profiles benchmark/routing-profiles/tb-lite-single-gpt-5-5.yaml \
  --model tb-lite-single-gpt-5-5 \
  --agent codex \
  --reasoning-effort xhigh \
  --n-concurrent 8 \
  --max-retries 2
```

Claude Code:

```bash
bash benchmark/run-baseline.sh \
  --harbor-path benchmark/datasets/openthoughts-tblite-closed-book \
  --routing-profiles benchmark/routing-profiles/tb-lite-single-opus-4-7.yaml \
  --model tb-lite-single-opus-4-7 \
  --agent claude-code \
  --reasoning-effort high \
  --n-concurrent 8 \
  --max-retries 2
```

Tune `--n-concurrent` for your machine and provider quota. Use `--task-id`, `--task-list-file`, or
`--n-tasks` for subsets.

## Inspect A Run

Run directories are created under `benchmark/tb_runs/`. The most useful artifacts are:

```text
run_manifest.json
server.log
harbor.log
routing_stats_final.json
jobs/<job-name>/result.json
jobs/<job-name>/<task-id>/agent/trajectory.json
```

The manifest records the command, git state, Harbor patch provenance, local dataset digest, copied
routing profile when present, direct-upstream metadata when Switchyard is disabled, book-mode
settings, agent version pins, log paths, and final Harbor status. Direct runs mark routing stats as
`not-requested`.

## Docker Image Notes

Baseline runs build `switchyard-baseline:local` from `benchmark/switchyard-server.Dockerfile`.
The default is to rebuild before each run so the container matches the current checkout.

To reuse an already built image:

```bash
SWITCHYARD_DOCKER_BUILD=0 bash benchmark/run-baseline.sh ...
```

Only reuse the image when you know it already contains the current Switchyard code and Rust extension.

## Troubleshooting

If the runner reports that the current Harbor patch is not applied cleanly, recreate or reinstall the
uv environment and rerun the patch command from this README.

If port `4000` is busy, pass a different port:

```bash
bash benchmark/run-baseline.sh ... --port 4001
```

If the Docker reachability preflight fails, check Docker/Compose first. The preflight proves the
task container can reach Switchyard through the benchmark Docker network.
For local debugging only, it can be bypassed with `SWITCHYARD_CLOSED_BOOK_PREFLIGHT=0`.
