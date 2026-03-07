# Dynamo Nemo Switchyard

Combined Switchyard + KV Router for [ai-dynamo](https://github.com/ai-dynamo/dynamo). Routes requests across multiple model pools (e.g., strong/weak) using pluggable model routers, then applies per-pool KV-aware routing to select the best worker.

**Architecture (2 hops instead of 3):**
```
Frontend -> Nemo Switchyard (model routing + KV routing) -> Worker
```

## Install

### Local development

```bash
git clone <this-repo> && cd dynamo-switchyard
uv venv && source .venv/bin/activate
uv pip install ai-dynamo        # provides frontend, vllm workers, and runtime
uv pip install .[routellm]      # this package + RouteLLM router support
```

### Kubernetes / Docker

Build a custom frontend image with switchyard pre-installed:

```bash
git clone <this-repo>
cd nemo-switchyard/dynamo-switchyard
docker build -f examples/k8s/Dockerfile.frontend-switchyard \
  -t my-registry/dynamo-frontend-switchyard:latest .
docker push my-registry/dynamo-frontend-switchyard:latest
```

Then use this image in your `DynamoGraphDeployment`. See
[`examples/k8s/switchyard-routellm.yaml`](examples/k8s/switchyard-routellm.yaml)
for a complete deployment example.

## Quick Start

### Prerequisites

- NATS + etcd running (dynamo runtime dependency). See the
  [ai-dynamo deployment docs](https://github.com/ai-dynamo/dynamo) for setup,
  e.g. from the ai-dynamo repo:
  ```bash
  docker compose -f deploy/docker-compose.yml up -d
  ```
- Model weights accessible (local path or HuggingFace ID)
- At least 2 GPUs (one per pool)

### Launch (recommended)

The easiest way to test is via the all-in-one launch script:

```bash
# Default: gpt-oss-20b (strong, GPU 0) + Llama-3.1-8B (weak, GPU 1)
./examples/run_combined.sh

# Custom models / GPUs:
STRONG_MODEL_PATH=/path/to/strong-model \
WEAK_MODEL_PATH=/path/to/weak-model \
STRONG_GPU=0 WEAK_GPU=1 \
ROUTELLM_ALGORITHM=bert \
ROUTELLM_THRESHOLD=0.5 \
./examples/run_combined.sh
```

The script launches all four components (strong worker, weak worker, switchyard,
frontend) and cleans up on exit. The frontend listens on port **8090**.

### Manual launch

To start each component in a separate terminal:

```bash
# Terminal 1: Strong pool worker (from ai-dynamo)
CUDA_VISIBLE_DEVICES=0 DYN_SYSTEM_PORT=8091 \
python -m dynamo.vllm \
    --model /path/to/strong-model \
    --served-model-name "strong-internal" \
    --endpoint "dyn://dynamo.strong_vllm.generate" \
    --connector none \
    --enforce-eager \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192

# Terminal 2: Weak pool worker (from ai-dynamo)
CUDA_VISIBLE_DEVICES=1 DYN_SYSTEM_PORT=8092 \
python -m dynamo.vllm \
    --model /path/to/weak-model \
    --served-model-name "weak-internal" \
    --endpoint "dyn://dynamo.weak_vllm.generate" \
    --connector none \
    --enforce-eager \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192

# Terminal 3: Nemo Switchyard (from this package)
python -m dynamo.nemo_switchyard \
    --model-name my-model \
    --model-path /path/to/weak-model \
    --pool strong=dynamo.strong_vllm.generate \
    --pool weak=dynamo.weak_vllm.generate \
    --pool-model-path "strong=/path/to/strong-model" \
    --model-router routellm \
    --routellm-algorithm bert \
    --routellm-threshold 0.5 \
    --routellm-strong-pool strong \
    --routellm-weak-pool weak \
    --router-block-size 128 \
    --no-router-kv-events

# Terminal 4: Frontend (from ai-dynamo)
python -m dynamo.frontend --router-mode kv --http-port 8090
```

> **Important:** Workers must use unique `--served-model-name` values (e.g.,
> `strong-internal`, `weak-internal`) that differ from the switchyard's
> `--model-name`. If they share the same name, the frontend may discover workers
> directly and bypass the switchyard. Use `--connector none` when running
> multiple vLLM workers on the same machine to avoid NIXL/UCX resource conflicts.

### Test

```bash
# Simple query (should route to weak pool at threshold 0.5):
curl http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"Hi"}],"max_tokens":20}'

# Complex query (should route to strong pool):
curl http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"Explain the theory of relativity in detail"}],"max_tokens":50}'
```

Check routing decisions in the switchyard logs — look for `Routed to strong pool`
or `Routed to weak pool`.

## Tokenization and Re-tokenization

The frontend tokenizes incoming requests before sending them to the switchyard.
`--model-path` tells the switchyard which tokenizer the frontend used, so it can
decode token IDs back to text when needed.

When pools serve **different models** with different tokenizers (as in the example
above), the switchyard automatically re-tokenizes for the target pool:

```
Frontend tokenizes (Llama tokenizer)
  -> Switchyard receives token_ids
  -> Model router selects pool (e.g., "strong")
  -> Switchyard decodes back to text (using --model-path tokenizer)
  -> Re-tokenizes with the strong pool's tokenizer (nvidia/gpt-oss-20b)
  -> KV router forwards to best worker in pool
```

Use `--pool-model-path` to specify each pool's tokenizer. Pools that use the
same model as `--model-path` skip re-tokenization automatically.

When all pools use the **same model**, `--pool-model-path` is not needed and no
re-tokenization occurs.

## CLI Reference

```
python -m dynamo.nemo_switchyard --help
```

Key options:

| Flag | Description |
|------|-------------|
| `--model-name` | Service name for frontend discovery. Must **not** match `--served-model-name` on workers (workers use internal names to avoid frontend bypass) |
| `--model-path` | Tokenizer used by the frontend (must match the frontend's tokenizer). Also used by RouteLLM to decode token IDs back to text for classification |
| `--pool` | Pool definition: `name=namespace.component.endpoint` (repeatable) |
| `--pool-model-path` | Per-pool tokenizer override: `pool_name=model_path` (repeatable). Only needed when a pool's model differs from `--model-path` |
| `--model-router` | Router strategy for pool selection (default: `routellm`) |
| `--routellm-algorithm` | RouteLLM algorithm: `mf`, `bert`, `causal_llm`, `sw_ranking`, `random` |
| `--routellm-threshold` | Classification threshold (higher = more requests to weak pool) |
| `--router-block-size` | KV cache block size for routing decisions |
| `--no-router-kv-events` | Predict cache state instead of receiving worker events |

## How It Works

```
Client request
  -> Frontend tokenizes text (using --model-path tokenizer)
  -> Frontend's KV Router selects the switchyard
  -> Switchyard receives token_ids
  -> Model Router decodes token_ids back to text, classifies -> selects pool
  -> Re-tokenize if pool uses a different model than the frontend
  -> Per-pool KV Router selects best worker (by KV cache overlap)
  -> Worker generates response
  -> Response streams back to client
```

1. **Frontend KV Router** selects the switchyard (which registers itself as a model via `register_model`). With a single switchyard instance this is trivial; with multiple switchyard replicas it load-balances across them.
2. **Model Router** (e.g., RouteLLM BERT) decodes token IDs back to text using the frontend tokenizer, then classifies the request and selects a pool (strong/weak).
3. **Re-tokenization** (if needed): when the target pool uses a different tokenizer than the frontend, the switchyard decodes and re-encodes the token IDs for the target pool's model.
4. **Per-pool KV Router** picks the best worker within the selected pool based on KV cache overlap. Each pool has its own `KvRouter` instance that only sees workers registered on that pool's endpoint.
5. Response streams back through the switchyard to the frontend.

### RouteLLM Threshold

The `--routellm-threshold` controls the strong/weak split. Higher values route
more requests to the weak pool. Typical values with the BERT algorithm:

- `0.35` — most requests go to the strong pool
- `0.5` — balanced split (simple queries → weak, complex → strong)
- `0.7` — most requests go to the weak pool
