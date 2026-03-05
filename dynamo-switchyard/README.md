# Dynamo Nemo Switchyard

Combined Switchyard + KV Router for [ai-dynamo](https://github.com/ai-dynamo/dynamo). Routes requests across multiple model pools (e.g., strong/weak) using pluggable model routers, then applies per-pool KV-aware routing to select the best worker.

**Architecture (2 hops instead of 3):**
```
Frontend -> Nemo Switchyard (model routing + KV routing) -> Worker
```

## Install

```bash
git clone <this-repo> && cd dynamo-switchyard
uv venv && source .venv/bin/activate
uv pip install ai-dynamo
uv pip install .              # add .[routellm] for RouteLLM router support
```

## Quick Start

### Prerequisites

- NATS + etcd running (dynamo runtime dependency):
  ```bash
  docker compose -f deploy/docker-compose.yml up -d
  ```
- Model weights accessible (local path or HuggingFace ID)

### Launch

This example routes between two pools:
- **Strong pool**: `nvidia/gpt-oss-20b`
- **Weak pool**: `meta-llama/Llama-3.1-8B-Instruct`

Start each component in a separate terminal:

```bash
# Terminal 1: Strong pool worker
DYN_SYSTEM_PORT=8081 python -m dynamo.vllm \
    --model-path nvidia/gpt-oss-20b \
    --served-model-name my-model \
    --namespace dynamo --component-name strong_vllm

# Terminal 2: Weak pool worker
DYN_SYSTEM_PORT=8082 python -m dynamo.vllm \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --served-model-name my-model \
    --namespace dynamo --component-name weak_vllm

# Terminal 3: Nemo Switchyard (model router + KV router)
python -m dynamo.nemo_switchyard \
    --model-name my-model \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --pool strong=dynamo.strong_vllm.generate \
    --pool weak=dynamo.weak_vllm.generate \
    --pool-model-path "strong=nvidia/gpt-oss-20b" \
    --pool-model-path "weak=meta-llama/Llama-3.1-8B-Instruct" \
    --model-router routellm \
    --routellm-algorithm bert \
    --routellm-threshold 0.5 \
    --routellm-strong-pool strong \
    --routellm-weak-pool weak \
    --router-block-size 128 \
    --no-router-kv-events

# Terminal 4: Frontend
python -m dynamo.frontend --router-mode kv
```

See `examples/` for full launch scripts.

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
| `--model-name` | Service name for registration (must match `--served-model-name` on workers) |
| `--model-path` | Tokenizer used by the frontend (must match the frontend's tokenizer) |
| `--pool` | Pool definition: `name=namespace.component.endpoint` (repeatable) |
| `--pool-model-path` | Per-pool tokenizer override: `pool_name=model_path` (repeatable). Only needed when a pool's model differs from `--model-path` |
| `--model-router` | Router strategy for pool selection (default: `routellm`) |
| `--routellm-algorithm` | RouteLLM algorithm: `mf`, `bert`, `causal_llm`, `sw_ranking`, `random` |
| `--routellm-threshold` | Classification threshold (higher = more requests to weak pool) |
| `--router-block-size` | KV cache block size for routing decisions |
| `--no-router-kv-events` | Predict cache state instead of receiving worker events |

## How It Works

1. **Model Router** (e.g., RouteLLM) classifies each request and selects a pool (strong/weak)
2. **Re-tokenization** (if needed): when the target pool uses a different tokenizer than the frontend, the switchyard decodes and re-encodes the token IDs
3. **KV Router** picks the best worker within the selected pool based on KV cache overlap
4. Response streams back through the switchyard to the frontend
