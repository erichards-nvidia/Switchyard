# Getting Started with Switchyard

## Prerequisites

- Python 3.12 or later
- macOS or Linux
- An API key for your backend (NVIDIA Inference Hub, OpenAI, Anthropic, etc.)

## Install

```bash
pip install switchyard[cli]
```

## Configure

Interactive setup — saves your provider credentials and routing bundle to
`~/.config/switchyard/`. All paths below pick them up automatically at runtime.

```bash
switchyard configure
```

Or non-interactively with a routing-profile YAML:

```bash
cat > routes.yaml <<'EOF'
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  smart:
    type: random_routing
    strong:
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      model: nvidia/nvidia/nemotron-3-super-v3
    strong_probability: 0.3
    fallback_target_on_evict: strong
EOF

switchyard --routing-profiles routes.yaml -- configure
```

> **Caching note.** For Claude/Anthropic tiers, set `format: anthropic` (or `auto`). The native `/v1/messages` path preserves `cache_control`, which is what enables prompt caching. `format: openai` routes Claude through OpenAI-format translation that strips `cache_control`: the request still succeeds, but caching silently never engages and you pay full input price. `auto` probes the endpoint and picks the native path when it is available, falling back to `openai`.

Inspect what was saved:

```bash
switchyard configure --show          # redacted snapshot
switchyard configure --show --check  # also probes GET /models
```

---

## Path A — Server mode

Serves the saved routing bundle as a long-running proxy. Any client that speaks
OpenAI Chat Completions, Anthropic Messages, or OpenAI Responses API can connect.

```bash
switchyard serve
```

Test with curl:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "smart", "messages": [{"role": "user", "content": "hello"}]}'
```

**CI pattern:** run `switchyard --routing-profiles routes.yaml -- configure` in
your environment setup, then `switchyard serve` in your service start step — no
flags needed at serve time.

> **Override (dev / one-off work):** pass `--routing-profiles` to use a different
> bundle for a session without overwriting your saved config:
> ```bash
> switchyard --routing-profiles dev.yaml -- serve --port 4001
> ```

---

## Path B — Agent launcher

Starts a proxy and spawns a coding agent against it in one command. The proxy
shuts down when the agent exits. The live stats footer shows per-tier token usage.

```bash
switchyard launch claude      # Claude Code
switchyard launch codex       # Codex CLI
switchyard launch openclaw    # OpenClaw
```

Each launcher reads the routing bundle and provider credentials saved by
`switchyard configure`.

> **Override (dev / one-off work):** pass `--routing-profiles` (global switchyard
> flag) or `--model` (launcher flag) to use a different bundle or single model for
> a session without changing your saved config (the two are mutually exclusive):
> ```bash
> switchyard --routing-profiles dev.yaml -- launch claude
> switchyard launch claude --model nvidia/moonshotai/kimi-k2.5
> ```

---

## Routing profiles

All route types work with both [Path A](#path-a--server-mode) and
[Path B](#path-b--agent-launcher). Declare a type in your YAML, run
`switchyard --routing-profiles routes.yaml -- configure`, then `serve` or `launch` as above.

### Supported routing algorithms

| Algorithm | What it does | Config |
|---|---|---|
| [Random Routing](routing_algorithms/random_routing.md) | Fixed strong/weak traffic split. Good for A/B tests and baselines. | `random_routing` |
| [LLM Classifier Routing](routing_algorithms/llm_classifier_routing.md) | Classifier model chooses `weak` or `strong` per request. | `deterministic` |
| [Cascade Routing](routing_algorithms/cascade_routing.md) | Tool-result signals choose `weak` or `strong`; optional classifier for unclear cases. | `cascade` |
| [Latency Service Routing](routing_algorithms/latency_service_routing.md) | Chooses the healthiest, lowest-latency endpoint for a model. | `latency_service` |
| [Sticky Routing](routing_algorithms/sticky_routing.md) | Keeps supported multi-turn conversations on one tier or endpoint. | `session_affinity` |

### Random routing

Route a fraction of requests to a stronger model:

```yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  smart:
    type: random_routing
    strong:
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      model: nvidia/nvidia/nemotron-3-super-v3
    strong_probability: 0.3            # 30% of requests go to strong
    fallback_target_on_evict: strong
```

See [Random Routing](routing_algorithms/random_routing.md) for the algorithm,
config examples, and tuning guidance.

### Cascade routing

Picks strong or weak per request from tool-result-history signals — strong handles
exploration and error recovery, weak handles mechanical implementation. An optional
classifier breaks ties when signals are ambiguous:

```yaml
routes:
  cascade:
    type: cascade
    picker: cascade_strong_default   # or cascade_weak_default
    confidence_threshold: 0.7
    fallback_target_on_evict: strong
    strong:
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      model: nvidia/nvidia/nemotron-3-super-v3
    # classifier:  # optional — omit to use signals only; see routing_algorithms/cascade_routing.md
```

See [Cascade Routing](routing_algorithms/cascade_routing.md) for picker layers, signal dimensions,
and calibration data.

### LLM-as-classifier routing

A classifier LLM routes each request to strong or weak based on task complexity:

```yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  smart:
    type: deterministic
    profile: coding_agent
    fallback_target_on_evict: strong
    strong:
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      model: nvidia/nvidia/nemotron-3-super-v3
    classifier:
      model: gcp/google/gemini-3.5-flash
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
      min_confidence: 0.0
      fail_open: true
      recent_turn_window: 4        # trailing turns plus first-user/system anchors
      max_request_chars: 16000     # cap serialized request context sent to classifier
      # prompt: |                  # optional; omit for the profile's built-in prompt
      #   Classify this coding-agent request as SIMPLE, MEDIUM, COMPLEX,
      #   REASONING, TOOL_PLANNING, or ABSTAIN. Return JSON only.
```

`classifier.prompt` replaces the built-in prompt for the selected profile. Leave it unset or blank
to use the default. `classifier.max_request_chars` limits how much serialized request context is
sent to the classifier before truncation, which is useful for cost control and reproducible
evaluation runs.

See [LLM Classifier Routing](routing_algorithms/llm_classifier_routing.md) for the
algorithm, profile policies, and enablement details.

#### Serving the weak tier from your own endpoint

Each tier can set its own `base_url` / `api_key`, overriding `defaults`. This
points the weak tier at a model you host yourself — e.g. a freshly trained
checkpoint served with your own `vllm serve` — while the strong and classifier
tiers stay on the shared endpoint. Switchyard does not manage the server; you
stand it up and point a tier at it.

```bash
# Terminal 1 — your own server (any OpenAI-compatible runtime):
vllm serve ./my-rl-qwen --served-model-name my-rl-qwen --port 8000
```

```yaml
# routes.yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  local-weak:
    type: deterministic
    profile: coding_agent
    fallback_target_on_evict: strong
    strong:
      model: aws/anthropic/bedrock-claude-opus-4-7
    weak:
      model: my-rl-qwen                   # must match vllm --served-model-name
      base_url: http://localhost:8000/v1  # your local server
      api_key: dummy                      # a no-auth local server ignores this
    classifier:
      model: gcp/google/gemini-3.5-flash
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
```

Save it as your default, then launch — weak-classified turns go to your local
server; strong and classifier turns stay on the shared endpoint:

```bash
switchyard --routing-profiles routes.yaml -- configure
switchyard launch claude
```

### Plan-execute

A strong planner decomposes each turn (cadence 2 by default); a cheap executor
continues from the plan:

```yaml
routes:
  plan-execute:
    type: plan_execute
    cadence_n: 2
    planner:
      model: nvidia/moonshotai/kimi-k2.5
    executor:
      model: nvidia/nvidia/nemotron-3-super-v3
```

### Multiple routes in one bundle

A single YAML can declare multiple routes — each becomes a registered model id
on `GET /v1/models`. The first declared route is the launcher's initial model.

```yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  passthrough:
    type: model
    target: nvidia/moonshotai/kimi-k2.5

  smart:
    type: random_routing
    strong:
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      model: nvidia/nvidia/nemotron-3-super-v3
    strong_probability: 0.3
    fallback_target_on_evict: strong
```

---

## Path C — Python library

Embed Switchyard directly in your application without a separate proxy process:

```python
import asyncio
from switchyard import ChatRequest, PassthroughProfileConfig, ProfileSwitchyard

switchyard = ProfileSwitchyard(PassthroughProfileConfig(
    api_key="sk-...",
    base_url="https://inference-api.nvidia.com/v1",
).build())

async def chat(user_message: str) -> str:
    request = ChatRequest.openai_chat({
        "model": "nvidia/moonshotai/kimi-k2.5",
        "messages": [{"role": "user", "content": user_message}],
    })
    response = await switchyard.call(request)
    return response["choices"][0]["message"]["content"]

print(asyncio.run(chat("What is 2+2?")))
```

To host the chain as an HTTP server:

```python
import uvicorn
from switchyard import PassthroughProfileConfig, ProfileSwitchyard, build_switchyard_app

switchyard = ProfileSwitchyard(PassthroughProfileConfig(
    api_key="sk-...",
    base_url="https://inference-api.nvidia.com/v1",
).build())
uvicorn.run(build_switchyard_app(switchyard), port=4000)
```

---

## Troubleshooting

**No API key / auth error**

```bash
switchyard configure          # re-run interactive setup to update credentials
switchyard configure --show   # confirm what key source is in use
```

For launchers and verification, you can pass `--api-key` directly. For `serve`, put credentials in the routing-profile YAML or saved config.

```bash
switchyard launch claude --api-key sk-...
switchyard verify --api-key sk-...
```

**Connection refused**

Check health: `curl http://localhost:4000/health`

**Telemetry header opt-out**

Switchyard adds an `X-Switchyard-Version` header to outbound LLM calls for
release attribution. No request or response content is included. To disable:

```bash
export SWITCHYARD_TELEMETRY_OPT_OUT=1
```

**Development setup**

```bash
git clone https://github.com/NVIDIA-dev/switchyard.git
cd switchyard
uv sync
source .venv/bin/activate
uv run pytest tests/ -v
uv run ruff check .
uv run mypy switchyard
```

---

## Next steps

- [CLI Reference](cli_reference.md) — full flag reference for every verb
- [Architecture](architecture.md) — the four-role chain and protocol translation
- [Random Routing](routing_algorithms/random_routing.md) — fixed strong/weak split routing
- [LLM Classifier Routing](routing_algorithms/llm_classifier_routing.md) — classifier-driven strong/weak routing
- [Cascade Routing](routing_algorithms/cascade_routing.md) — picker layers, signal dimensions, calibration
- [Latency Service Routing](routing_algorithms/latency_service_routing.md) — health and latency-aware endpoint routing
- [Sticky Routing](routing_algorithms/sticky_routing.md) — conversation-level route affinity
