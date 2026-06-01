<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust Server Smoke

This directory contains a minimal live smoke for the Rust Axum server backed by
the user-facing `SwitchyardConfig` shape: shared endpoints, shared targets, and
named profiles.

Run from the repository root:

```bash
export NVIDIA_API_KEY="nvapi-..."
./crates/switchyard-server/examples/smoke.sh
```

The script:

- validates `smoke.toml` with `switchyard-server --dry-run`
- starts `switchyard-server`
- checks `/health`
- checks `/v1/models`, including profile routes, direct target IDs, and direct target model IDs
- sends OpenAI Chat, Anthropic Messages, and OpenAI Responses requests
- sends OpenAI Chat requests directly to a configured target ID and target model
- checks `/v1/routing/stats`
- resets stats

The example uses a shared endpoint, loader-time environment interpolation, and
profile-owned pipeline/backend expansion:

```toml
[endpoints.nvidia]
base_url = "https://inference-api.nvidia.com/v1"
api_key = "${NVIDIA_API_KEY}"

[targets.strong]
expose = true
endpoint = "nvidia"

[profiles.random-profile]
type = "random-routing"
```

Use another OpenAI-compatible endpoint by copying `smoke.toml`, changing the
shared endpoint, targets, and placeholder variable, then passing the
config path.

Use `SWITCHYARD_SMOKE_PORT` if port `4000` is already occupied.
