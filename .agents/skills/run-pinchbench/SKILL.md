---
name: run-pinchbench
description: Run PinchBench benchmarks via openclaw against a nemo-switchyard RouteLLM router with configurable strong/weak routing. Use when asked to run PinchBench, benchmark with openclaw, compare routing thresholds, or sweep routing percentages for cost-accuracy tradeoffs.
---

# Run PinchBench via Switchyard Router

Run PinchBench (23 agent tasks, automated + LLM-judged) via openclaw through a nemo-switchyard RouteLLM router. Supports single runs, repeated runs, and multi-threshold sweeps.

## Parameters

Extract these from the user's request. Use defaults if not specified:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `strong_model` | `openai/openai/gpt-5.4` | Strong/expensive model (routed via v1/responses) |
| `weak_model` | `nvidia/nvidia/nemotron-3-super-v3` | Weak/free model (routed via v1/chat/completions) |
| `judge_model` | `aws/anthropic/bedrock-claude-opus-4-6` | LLM judge for grading (via v1/chat/completions) |
| `api_base` | `https://inference-api.nvidia.com/v1` | NVIDIA inference API base URL |
| `threshold` | `0.0` | Routing threshold (0.0 = 100% strong, 1.0 = 100% weak) |
| `port` | `4000` | Server port |
| `runs` | `1` | Number of repeated runs per task (`--runs N`) |
| `mode` | `switchyard` | `switchyard`, `direct`, `both`, or `sweep` |
| `sweep_thresholds` | `0.0,0.25,0.50,0.75,1.0` | Comma-separated thresholds for sweep mode |

## Critical Learnings (Read Before Starting)

### 1. Permission workarounds

The `~/.openclaw` directory and `/tmp/pinchbench` may be owned by another user. Always redirect:

```bash
export OPENCLAW_STATE_DIR=/tmp/openclaw-state
export PINCHBENCH_RUN_ROOT=/tmp/pinchbench-local
export UV_CACHE_DIR=/tmp/uv-cache-local
```

### 2. Provider naming — MUST use unknown names

openclaw overwrites `models.json` for known providers (`nvidia`, `openai`, `anthropic`, etc.) on agent startup. You MUST use provider names that openclaw does not recognize:

| Purpose | Provider name | Why |
|---------|--------------|-----|
| Direct NVIDIA endpoint | `custom` | `nvidia` would be overwritten |
| Switchyard router | `custom-sw` | Unknown to openclaw |
| Switchyard with threshold % | `custom-sw-25`, `custom-sw-50`, etc. | One per threshold |
| LLM Judge | `nv-judge` | `anthropic` would be overwritten |

### 3. Judge prompt chunking fix

The default `PINCHBENCH_MAX_MSG_CHARS=4000` splits long judge prompts into 6+ chunks, causing Claude Opus to fail JSON parsing. This silently causes **0% on all LLM-judged tasks**. Always set:

```bash
export PINCHBENCH_MAX_MSG_CHARS=100000
```

### 4. Script patching required

The PinchBench skill scripts have hardcoded paths that must be patched. See Step 4 for exact patches.

### 5. Python environment

Always use the nemo-switchyard venv, never system Python:
```bash
/localhome/local-zengyuanl/nemo-switchyard/.venv/bin/python
```

### 6. openclaw binary PATH

```bash
export PATH=/localhome/local-zengyuanl/.npm-global/bin:$PATH
```

### 7. API format mapping

| Model type | `api_format` in switchyard | openclaw `api` field | Endpoint used |
|-----------|--------------------------|---------------------|---------------|
| Strong (GPT-5.4) | `openai-responses` | `openai-responses` | `/v1/responses` |
| Weak (Nemotron) | `openai` | `openai-completions` | `/v1/chat/completions` |
| Judge (Claude Opus) | N/A (direct) | `openai-completions` | `/v1/chat/completions` |

### 8. Expected scores (15-run averages)

| % Weak | Accuracy | Cost/Task (GPT-5.4) | Savings |
|-------:|--------:|---------:|--------:|
| 0% | 85.7% | $0.0995 | baseline |
| 25% | 86.7% | $0.0775 | -22% |
| 50% | 84.6% | $0.0502 | -50% |
| 75% | 84.0% | $0.0241 | -76% |
| 100% | 72.1% | $0.0000 | -100% |

## Workflow

### Step 1: Read API key

```bash
echo $NVIDIA_API_KEY
```

If empty, stop and tell the user:
> Set `NVIDIA_API_KEY` before running. Example: `export NVIDIA_API_KEY=sk-...`

### Step 2: Verify prerequisites

Run these checks in parallel. Report any failures and stop:

```bash
/localhome/local-zengyuanl/.npm-global/bin/openclaw --version 2>&1 | head -1
/localhome/local-zengyuanl/nemo-switchyard/.venv/bin/python --version
ls /localhome/local-zengyuanl/skill/scripts/benchmark.py
```

### Step 3: Create writable directories

```bash
mkdir -p /tmp/openclaw-state/agents
mkdir -p /tmp/pinchbench-local/judge
mkdir -p /tmp/skill-local/scripts
mkdir -p /tmp/uv-cache-local
```

### Step 4: Copy and patch skill scripts (idempotent)

**Check first**: `grep -q "PINCHBENCH_RUN_ROOT" /tmp/skill-local/scripts/benchmark.py 2>/dev/null && echo PATCHED || echo NEEDS_PATCH`

If `PATCHED`, skip to Step 5. If `NEEDS_PATCH`:

#### 4a: Copy scripts

```bash
cp /localhome/local-zengyuanl/skill/scripts/*.py /tmp/skill-local/scripts/
cp -r /localhome/local-zengyuanl/skill/tasks /tmp/skill-local/
```

#### 4b: Patch benchmark.py

Two edits to `/tmp/skill-local/scripts/benchmark.py`:

**Edit 1** — replace:
```python
    run_root = Path("/tmp/pinchbench")
```
with:
```python
    run_root = Path(os.environ.get("PINCHBENCH_RUN_ROOT", "/tmp/pinchbench"))
```

**Edit 2** — replace:
```python
    agent_workspace = Path(f"/tmp/pinchbench/{run_id}/agent_workspace")
```
with:
```python
    agent_workspace = run_root / run_id / "agent_workspace"
```

#### 4c: Patch lib_agent.py

Two edits to `/tmp/skill-local/scripts/lib_agent.py`:

**Edit 1** — replace:
```python
    main_skills_dir = Path.home() / ".openclaw" / "workspace" / "skills"
```
with:
```python
    _openclaw_state = os.environ.get("OPENCLAW_STATE_DIR")
    _openclaw_base = Path(_openclaw_state) if _openclaw_state else Path.home() / ".openclaw"
    main_skills_dir = _openclaw_base / "workspace" / "skills"
```

**Edit 2** — replace:
```python
def _get_agent_store_dir(agent_id: str) -> Path:
    base_dir = Path.home() / ".openclaw" / "agents"
```
with:
```python
def _get_agent_store_dir(agent_id: str) -> Path:
    openclaw_state = os.environ.get("OPENCLAW_STATE_DIR")
    base_dir = Path(openclaw_state) / "agents" if openclaw_state else Path.home() / ".openclaw" / "agents"
```

#### 4d: Patch lib_grading.py

Three edits to `/tmp/skill-local/scripts/lib_grading.py`:

**Edit 1** — add `import os` to the imports:
```python
import json
import logging
import re
```
becomes:
```python
import json
import logging
import os
import re
```

**Edit 2** — replace:
```python
    judge_workspace = Path(f"/tmp/pinchbench/judge/{task.task_id}")
```
with:
```python
    _judge_run_root = Path(os.environ.get("PINCHBENCH_RUN_ROOT", "/tmp/pinchbench"))
    judge_workspace = _judge_run_root / "judge" / task.task_id
```

**Edit 3** — replace:
```python
    workspace = Path("/tmp/pinchbench/judge/workspace")
```
with:
```python
    workspace = Path(os.environ.get("PINCHBENCH_RUN_ROOT", "/tmp/pinchbench")) / "judge" / "workspace"
```

### Step 5: Write the switchyard server script (idempotent)

**Check first**: `test -f /tmp/run_responses_router_server.py && echo EXISTS || echo MISSING`

If `EXISTS`, skip. If `MISSING`, write `/tmp/run_responses_router_server.py` with this content:

```python
#!/usr/bin/env python3
"""
RouteLLM router server with native v1/responses support.

Strong model → client.responses.create() via /v1/responses
Weak model  → litellm / client.chat.completions.create() via /v1/chat/completions

Usage: python /tmp/run_responses_router_server.py [--port 4000] [--threshold 0.0]
"""
import json, logging, os, sys, time
from typing import TYPE_CHECKING, Any, AsyncGenerator

sys.path.insert(0, "/localhome/local-zengyuanl/nemo-switchyard")

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig, ModelConfig, NemoSwitchyardRouteLLMStrategyConfig, ReasoningEffortPolicy,
)
from nemo_switchyard.server.nemo_switchyard_server import NemoSwitchyardServer
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig
from nemo_switchyard.server.endpoints import HealthEndpoint, OpenAIChatEndpoint
from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint
from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import NemoSwitchyardRouteLLMStrategy

if TYPE_CHECKING:
    from fastapi import FastAPI
    from nemo_switchyard.proxy_context import ProxyContext

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

API_KEY = os.environ["NVIDIA_API_KEY"]
API_BASE = os.environ.get("NVIDIA_API_BASE", "https://inference-api.nvidia.com/v1")
STRONG_MODEL = os.environ.get("STRONG_MODEL", "openai/openai/gpt-5.4")
WEAK_MODEL = os.environ.get("WEAK_MODEL", "openai/nvidia/nvidia/nemotron-3-super-v3")

_PROXY_KEYS = {"_proxy_session_id", "_proxy_defer_tool_results"}
_native_routes = APIRouter()

async def _stream_responses_sse(stream: Any) -> AsyncGenerator[str, None]:
    async for event in stream:
        if hasattr(event, "model_dump"):
            data = json.dumps(event.model_dump(exclude_none=True))
        elif isinstance(event, dict):
            data = json.dumps(event)
        else:
            data = str(event)
        yield f"data: {data}\n\n"
    yield "data: [DONE]\n\n"

@_native_routes.post("/v1/responses", response_model=None)
@_native_routes.post("/responses", response_model=None, include_in_schema=False)
async def native_responses(request: Request):
    proxy = request.app.state.proxy
    body: dict[str, Any] = await request.json()
    clean = {k: v for k, v in body.items() if k not in _PROXY_KEYS}
    stream = clean.pop("stream", False)
    logger.info("Native responses request: model=%s stream=%s", clean.get("model"), stream)
    if stream:
        clean["stream"] = True
        sdk_stream = await proxy.aresponses(**clean)
        return StreamingResponse(_stream_responses_sse(sdk_stream), media_type="text/event-stream")
    response = await proxy.aresponses(**clean)
    if hasattr(response, "model_dump"):
        return JSONResponse(content=response.model_dump(exclude_none=True))
    if isinstance(response, dict):
        return JSONResponse(content=response)
    return JSONResponse(content=response.to_dict() if hasattr(response, "to_dict") else str(response))

class PinchBenchResponsesEndpoint(NemoSwitchyardEndpoint):
    def register(self, app: "FastAPI") -> None:
        app.include_router(_native_routes, tags=["OpenAI Responses API (native)"])

class ResponsesAwareRouteLLMStrategy(NemoSwitchyardRouteLLMStrategy):
    """Extends RouteLLM strategy with 'openai-responses' backend support.

    When a model's ModelBackendConfig has api_format='openai-responses':
    - Chat Completions → client.chat.completions.create() (same AsyncOpenAI client)
    - Responses API    → client.responses.create() natively (bypasses litellm)
    """
    def __init__(self, config: NemoSwitchyardRouteLLMStrategyConfig) -> None:
        super().__init__(config)
        self._async_openai_responses_clients: dict[str, Any] = {}
        model_cfgs = {
            config.strong_model: config.strong_model_config,
            config.weak_model: config.weak_model_config,
        }
        for model_name, mcfg in model_cfgs.items():
            if mcfg.backend is None or mcfg.backend.api_format != "openai-responses":
                continue
            bc = mcfg.backend
            from openai import AsyncOpenAI as _AsyncOpenAI, OpenAI as _OpenAI
            client_kwargs: dict[str, Any] = {}
            if bc.api_key: client_kwargs["api_key"] = bc.api_key
            if bc.api_base: client_kwargs["base_url"] = bc.api_base
            if bc.timeout is not None: client_kwargs["timeout"] = bc.timeout
            async_client = _AsyncOpenAI(**client_kwargs)
            sync_client = _OpenAI(**client_kwargs)
            self._async_openai_responses_clients[model_name] = async_client
            self._async_openai_clients[model_name] = async_client
            self._openai_clients[model_name] = sync_client
            self._has_direct_backends = True
            logger.info("Responses-aware client for %s -> base_url=%s", model_name, bc.api_base)

    async def aprocess_responses(self, ctx: "ProxyContext", data: Any) -> Any:
        t0 = time.perf_counter()
        request_data = self._strip_proxy_keys(dict(data))
        threshold_override = self._pop_threshold_override(request_data)
        input_data = request_data.get("input", "")
        routed_model, classifier_score = self._route_model_for_responses(input_data, threshold_override)
        request_data["model"] = routed_model
        self._sanitize_params(request_data)
        self._apply_reasoning_effort_policy(request_data)
        if "max_output_tokens" not in request_data:
            default = self.config.default_max_tokens
            if default: request_data["max_output_tokens"] = default
        if self.config.no_cache_for_benchmark:
            self._inject_no_cache(request_data)
        routing_overhead_ms = (time.perf_counter() - t0) * 1000
        self._record_overhead(routing_overhead_ms)
        self._store_routing_metadata(ctx, routed_model, classifier_score, threshold_override, routing_overhead_ms)
        if self._stats_enabled: self._record_routing_decision(routed_model)
        if routed_model in self._async_openai_responses_clients:
            client = self._async_openai_responses_clients[routed_model]
            backend_model = self._get_backend_model_name(routed_model)
            call_data = {k: v for k, v in request_data.items() if k != "model"}
            logger.info("Direct responses.create() for %s -> backend=%s stream=%s", routed_model, backend_model, call_data.get("stream", False))
            response = await client.responses.create(model=backend_model, **call_data)
        else:
            from litellm import aresponses
            response = await aresponses(**self._build_litellm_extra(routed_model), **request_data)
        if self._stats_enabled and hasattr(response, "usage"):
            self._record_routing_usage(routed_model, response)
        return response

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "4000")))
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()
    os.environ.setdefault("OPENAI_API_KEY", API_KEY)
    config = NemoSwitchyardRouteLLMStrategyConfig(
        router_type="random", strong_model=STRONG_MODEL, weak_model=WEAK_MODEL,
        threshold=args.threshold, no_cache_for_benchmark=True,
        strong_model_config=ModelConfig(
            reasoning_effort_policy=ReasoningEffortPolicy.PASSTHROUGH, max_output_tokens=128_000,
            backend=ModelBackendConfig(api_base=API_BASE, api_key=API_KEY, api_format="openai-responses", model_name=STRONG_MODEL.replace("openai/", "", 1)),
        ),
        weak_model_config=ModelConfig(
            reasoning_effort_policy=ReasoningEffortPolicy.STRIP, max_output_tokens=128_000,
            backend=ModelBackendConfig(api_base=API_BASE, api_key=API_KEY, api_format="openai", model_name=WEAK_MODEL.replace("openai/", "", 1)),
        ),
    )
    strategy = ResponsesAwareRouteLLMStrategy(config)
    switchyard = NemoSwitchyard([strategy])
    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=[HealthEndpoint(), OpenAIChatEndpoint(), PinchBenchResponsesEndpoint()],
        config=NemoSwitchyardServerConfig(host="0.0.0.0", port=args.port),
    )
    logger.info("Starting responses-router on port %d, threshold=%.2f", args.port, args.threshold)
    server.serve()

if __name__ == "__main__":
    main()
```

### Step 6: Create agent model configs (idempotent)

For each agent, check if `models.json` already exists before writing. Replace `NVIDIA_API_KEY_VALUE` with the actual key from Step 1.

#### Switchyard router agent

The provider name depends on the threshold. For a single run, use `custom-sw`. For sweep, use `custom-sw-{pct}`.

Directory: `/tmp/openclaw-state/agents/bench-{PROVIDER}-switchyard-router/agent/`

`models.json`:
```json
{
  "providers": {
    "PROVIDER_NAME": {
      "baseUrl": "http://127.0.0.1:PORT/v1",
      "api": "openai-responses",
      "apiKey": "dummy",
      "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": false },
      "models": [{ "id": "switchyard-router", "name": "Switchyard Router" }]
    }
  }
}
```

`auth-profiles.json`:
```json
{
  "version": 1,
  "profiles": {
    "PROVIDER_NAME:manual": { "type": "api_key", "provider": "PROVIDER_NAME", "key": "dummy" }
  },
  "lastGood": { "PROVIDER_NAME": "PROVIDER_NAME:manual" }
}
```

#### Direct NVIDIA agent (for `direct` or `both` mode)

Provider: `custom`, model: the strong model ID.

Directory: `/tmp/openclaw-state/agents/bench-custom-{MODEL_SLUG}/agent/`

`models.json`:
```json
{
  "providers": {
    "custom": {
      "baseUrl": "https://inference-api.nvidia.com/v1",
      "api": "openai-responses",
      "apiKey": "NVIDIA_API_KEY_VALUE",
      "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": false },
      "models": [{ "id": "STRONG_MODEL_ID", "name": "Strong model (NVIDIA direct)" }]
    }
  }
}
```

#### Judge agent

Provider: `nv-judge`, model: the judge model ID.

Directory: `/tmp/openclaw-state/agents/bench-judge-nv-judge-{JUDGE_SLUG}/agent/`

`models.json`:
```json
{
  "providers": {
    "nv-judge": {
      "baseUrl": "https://inference-api.nvidia.com/v1",
      "api": "openai-completions",
      "apiKey": "NVIDIA_API_KEY_VALUE",
      "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": false },
      "models": [{ "id": "JUDGE_MODEL_ID", "name": "LLM Judge" }]
    }
  }
}
```

### Step 7: Start the switchyard server(s)

Skip if `mode=direct`.

#### Single run mode

Check if already running: `curl -s http://127.0.0.1:{port}/health 2>/dev/null`

If not healthy:
```bash
lsof -i :{port} -t 2>/dev/null | xargs kill -9 2>/dev/null || true
tmux new-session -d -s router 2>/dev/null || true
tmux send-keys -t router "cd /localhome/local-zengyuanl/nemo-switchyard && NVIDIA_API_KEY=$NVIDIA_API_KEY .venv/bin/python /tmp/run_responses_router_server.py --port {port} --threshold {threshold} > /tmp/responses-router.log 2>&1" Enter
```

Wait 5s, verify health. If unhealthy, check `tail -20 /tmp/responses-router.log`.

#### Sweep mode

Start one server per threshold on different ports. Use port mapping: base_port + pct (e.g., threshold=0.25 -> port 4025, threshold=1.0 -> port 4100).

```bash
for pct in 0 25 50 75 100; do
  threshold=$(echo "scale=2; $pct / 100" | bc)
  port=$((4000 + pct))
  # [pct=100 uses port 4100]
  tmux new-session -d -s "router-${pct}" 2>/dev/null || true
  tmux send-keys -t "router-${pct}" "cd /localhome/local-zengyuanl/nemo-switchyard && NVIDIA_API_KEY=$NVIDIA_API_KEY .venv/bin/python /tmp/run_responses_router_server.py --port $port --threshold $threshold > /tmp/responses-router-${pct}.log 2>&1" Enter
done
```

Wait 6s, verify all healthy.

### Step 8: Run the benchmark(s)

All benchmark commands MUST include these env vars:
```bash
export PATH=/localhome/local-zengyuanl/.npm-global/bin:$PATH
cd /tmp
OPENCLAW_STATE_DIR=/tmp/openclaw-state \
PINCHBENCH_RUN_ROOT=/tmp/pinchbench-{LABEL} \
PINCHBENCH_MAX_MSG_CHARS=100000 \
UV_CACHE_DIR=/tmp/uv-cache-local \
/localhome/local-zengyuanl/nemo-switchyard/.venv/bin/python \
  /tmp/skill-local/scripts/benchmark.py \
  --model {PROVIDER}/{MODEL_ID} \
  --runs {RUNS} \
  --judge nv-judge/{JUDGE_MODEL} \
  --no-upload 2>&1 | tee /tmp/pinchbench-{LABEL}.log
```

#### Single run mode

Run in a tmux window:
```bash
tmux new-session -d -s pinchbench 2>/dev/null || true
tmux send-keys -t pinchbench "..." Enter
```

#### Sweep mode

Run all thresholds in parallel, each in its own tmux window:
```bash
tmux new-session -d -s pinchbench-sweep 2>/dev/null || true
for pct in 0 25 50 75 100; do
  tmux new-window -t pinchbench-sweep -n "sw-${pct}pct" 2>/dev/null || true
  # Run benchmark with model=custom-sw-${pct}/switchyard-router
  # and PINCHBENCH_RUN_ROOT=/tmp/pinchbench-sw-${pct}
  # ...
done
```

### Step 9: Report status and monitoring

Tell the user which sessions were created, then provide monitoring commands:

```bash
# Quick progress across all runs
for pct in 0 25 50 75 100; do
  echo -n "${pct}% weak: "
  grep -cE "^.*INFO.*Task task_" /tmp/pinchbench-sw-${pct}.log 2>/dev/null | tr -d '\n'
  echo -n " tasks  "
  grep "Final score" /tmp/pinchbench-sw-${pct}.log 2>/dev/null || echo "(running)"
done

# Watch routing decisions
tail -f /tmp/responses-router-50.log | grep -E "routing|Direct responses"

# Check routing stats
curl -s http://127.0.0.1:4000/v1/routing/stats | python3 -m json.tool
```

### Step 10: Analyze results (after completion)

#### Extract scores

```bash
for pct in 0 25 50 75 100; do
  echo -n "${pct}% weak: "
  grep "Final score" /tmp/pinchbench-sw-${pct}.log 2>/dev/null || echo "incomplete"
done
```

#### Per-task breakdown

```bash
grep -E "Task task_" /tmp/pinchbench-sw-{pct}.log | grep -oE "task_[0-9]+_[a-z_]+: [0-9.]+/[0-9.]+ \([0-9]+%\)"
```

#### Cost estimation

Token usage is in the results JSON (written to `/tmp/results/` or `results/` in CWD). Calculate:

```python
# GPT-5.4 pricing: $2/1M input, $8/1M output, $1/1M cache_read
# Nemotron: $0 (self-hosted)
# cost = (total_tokens * pct_strong) * price_per_token
```

Use the chart-maker skill for visualization if the user requests plots.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| All tasks 0% with 0 tokens | openclaw not in PATH | `export PATH=/localhome/local-zengyuanl/.npm-global/bin:$PATH` |
| LLM-judged tasks all 0% | Judge prompt chunking | `PINCHBENCH_MAX_MSG_CHARS=100000` |
| `ModuleNotFoundError: openai` | Wrong Python | Use `.venv/bin/python` not `python` |
| `PermissionError: ~/.openclaw` | Dir owned by another user | `OPENCLAW_STATE_DIR=/tmp/openclaw-state` |
| `PermissionError: /tmp/pinchbench` | Dir owned by another user | `PINCHBENCH_RUN_ROOT=/tmp/pinchbench-local` |
| `models.json` overwritten on agent start | Provider name is known to openclaw | Use unknown names: `custom`, `custom-sw`, `nv-judge` |
| `uv cache permission denied` | Cache dir owned by another user | `UV_CACHE_DIR=/tmp/uv-cache-local` |
| `benchmark.log PermissionError` | CWD not writable | `cd /tmp` before running benchmark |
| Server port in use | Stale process | `lsof -i :4000 -t \| xargs kill -9` |
| `litellm.aresponses()` empty messages | Using old endpoint path | Use `PinchBenchResponsesEndpoint` + `ResponsesAwareRouteLLMStrategy` |
| High variance on task_22_second_brain | Non-deterministic agent file writing | Normal — need 10+ runs for stable average |
| Scores ~50% (much lower than expected) | Judge not running or failing silently | Check judge agent config + `PINCHBENCH_MAX_MSG_CHARS` |

## Key Files

| File | Purpose |
|------|---------|
| `/tmp/run_responses_router_server.py` | Switchyard server with v1/responses support |
| `/tmp/skill-local/scripts/benchmark.py` | Patched PinchBench runner |
| `/tmp/skill-local/scripts/lib_agent.py` | Patched openclaw agent helpers |
| `/tmp/skill-local/scripts/lib_grading.py` | Patched grading engine |
| `/tmp/openclaw-state/agents/` | Agent configs (models.json, auth-profiles.json) |
| `/tmp/pinchbench-*/` | Benchmark run data (per-task results, transcripts) |
| `/tmp/results/*.json` | Benchmark result JSONs with per-task token usage |
| `/tmp/responses-router*.log` | Server logs with routing decisions |
| `/tmp/pinchbench-*.log` | Benchmark stdout logs |

## Architecture Notes

### Native Responses routing in Switchyard

Switchyard now has a first-class `BackendFormat.RESPONSES` target mode. Use
that when a model/upstream must receive `/v1/responses` natively; regular
`BackendFormat.OPENAI` targets remain Chat Completions fallback targets.

Older temporary PinchBench harnesses used a local
`PinchBenchResponsesEndpoint` with custom routing glue to bypass forced
Responses-to-Chat translation and call `proxy.aresponses()` directly. Prefer the
first-class backend format in repo code; keep that temporary glue only for
legacy local harnesses that predate this support.

### Why api_format="openai-responses" was added

The existing `ModelBackendConfig` supports `"openai"` and `"anthropic"` formats. The `"openai-responses"` format tells `ResponsesAwareRouteLLMStrategy` to:
1. Create an `AsyncOpenAI` client for this model
2. Register it in both `_async_openai_responses_clients` (for Responses API) and `_async_openai_clients` (for Chat Completions)
3. In `aprocess_responses()`, use `client.responses.create()` instead of `litellm.aresponses()`

This allows a single server to route the same model to different API formats depending on the request type.
