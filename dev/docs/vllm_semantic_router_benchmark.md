# vLLM Semantic Router — TerminalBench 2.0 Benchmark

How to run TerminalBench 2.0 against the vLLM Semantic Router (vLLM-SR) via Harbor, using nemo-switchyard as the routing proxy.

## Architecture

```
Terminal 3: harbor run (TerminalBench 2.0)
  |
  | OPENAI_BASE_URL=http://127.0.0.1:4010/v1
  v
Terminal 2: run_vllm_sr_server.py (:4010)
  |
  | Calls vLLM-SR classification API
  | Applies confidence-threshold escalation
  |
  +--> vLLM-SR classify → "easy" → Nemotron Super (weak)
  +--> vLLM-SR classify → "hard" → GPT-5.2 (strong)
  +--> confidence < threshold  → GPT-5.2 (strong)
  |
Terminal 1: docker run vllm-sr:cuda (:8080)
  |
  | BERT classifier (mmBERT-32K on GPU)
  | Complexity signal (embedding similarity)
```

Three components run in separate terminals:

1. **vLLM-SR container** — runs the BERT domain classifier and complexity signal on GPU, exposes a classification API
2. **nemo-switchyard server** — receives LLM requests, calls vLLM-SR for classification, applies confidence-based routing, forwards to the selected LLM backend
3. **Harbor** — runs TerminalBench 2.0 tasks in Docker containers, makes LLM calls through the switchyard proxy

## Prerequisites

- Docker with NVIDIA GPU support (`nvidia-container-toolkit`)
- At least one NVIDIA GPU (H100 recommended; classifier runs on a single GPU)
- `NVIDIA_API_KEY` or `OPENAI_API_KEY` set (for inference.nvidia.com)
- Harbor installed (`pip install harbor` or via nemo-switchyard dev deps)
- The [vLLM Semantic Router](https://github.com/vllm-project/semantic-router) repo cloned locally

## Setup

### Step 1: Build the CUDA Docker image

The Dockerfile.cuda builds a GPU-accelerated vLLM-SR image with CUDA support for the BERT classifier. A reference copy is in `configs/vllm-sr/Dockerfile.cuda`.

```bash
cd /path/to/semantic-router
docker build \
    -f src/vllm-sr/Dockerfile.cuda \
    -t vllm-sr:cuda \
    .
```

This is a multi-stage build (~20-40 min first time) that compiles:
- Rust candle-binding with `--features cuda,flash-attn` (CUDA_COMPUTE_CAP=90 for H100)
- Go semantic router linked against CUDA libraries
- Final runtime image based on `nvidia/cuda:12.6.3-runtime-ubuntu24.04`

### Step 2: Prepare the experiment config

The vLLM-SR config defines models, routing signals, and decision rules. A reference config for TerminalBench is at `configs/vllm-sr/config-tb-experiment.yaml`.

Key settings in the config:

| Setting | Value | Purpose |
|---------|-------|---------|
| Strong model | `openai/gpt-5.2` | Complex tasks |
| Weak model | `nvidia/nvidia/nemotron-3-super-v3` | Routine tasks |
| Complexity signal | `coding-difficulty` | Embedding similarity with 20 hard + 20 easy candidate prompts |
| Domain classifier | `mmbert32k-intent-classifier-merged` | MMLU-style domain classification |
| `use_cpu` | `false` | GPU inference for BERT models |

### Step 3: Start the vLLM-SR container

```bash
docker run -d --name vllm-sr-cuda \
    --gpus "device=1" \
    -p 8080:8080 -p 8081:8081 \
    -v /path/to/config-tb-experiment.yaml:/app/config.yaml \
    -v /path/to/semantic-router/models:/app/models \
    vllm-sr:cuda
```

Wait for the classifier to load (~1-2 min). Verify:

```bash
curl -s http://localhost:8080/api/v1/classify/intent \
    -H "Content-Type: application/json" \
    -d '{"text": "implement a distributed lock manager"}' | python3 -m json.tool
```

You should see a JSON response with `recommended_model`, `classification`, and `matched_signals`.

### Step 4: Start the nemo-switchyard server

```bash
cd /path/to/nemo-switchyard
source .venv/bin/activate

python -m nemo_switchyard.server.run_vllm_sr_server \
    --port 4010 \
    --classification-url http://localhost:8080/api/v1/classify/intent \
    --default-model openai/openai/openai/gpt-5.2 \
    --strong-model openai/openai/openai/gpt-5.2 \
    --confidence-threshold 0.005 \
    --max-output-tokens 32000
```

| Flag | Value | Why |
|------|-------|-----|
| `--confidence-threshold 0.005` | Min classifier confidence to trust routing | Below this, escalate to strong model. Tuned so ~30% of requests go to strong. |
| `--max-output-tokens 32000` | Default max tokens | Prevents Nemotron Super from exceeding its 131K context window (input + output). |
| `--max-classification-chars 0` | No truncation | GPU classifier handles full-length prompts in ~32ms. Set to 1500 if using CPU. |

Verify the proxy is up:

```bash
curl -s http://localhost:4010/health
```

### Step 5: Run the benchmark

```bash
export OPENAI_BASE_URL=http://127.0.0.1:4010/v1
export OPENAI_API_KEY=dummy

harbor run \
    --dataset terminal-bench@2.0 \
    --agent terminus-2 \
    --model openai/gpt-5.2 \
    --n-concurrent 4 \
    --agent-timeout-multiplier 4.0 \
    --ak reasoning_effort=medium
```

The benchmark takes 5-8 hours for the full 89-task suite. Monitor routing stats:

```bash
curl -s http://localhost:4010/v1/routing/stats | python3 -m json.tool
```

## Confidence-Based Routing

The vLLM-SR classifier returns a confidence score with each classification. The nemo-switchyard plugin uses this for routing:

- **confidence >= threshold** → trust the classifier's decision (usually routes to weak)
- **confidence < threshold** → escalate to strong model (uncertain = harder task)

The threshold controls the strong/weak split. GPU and CPU classifiers produce different confidence distributions because truncation changes what the BERT model sees. Tune the threshold empirically by checking `/v1/routing/stats` during a short smoke test.

## CPU vs GPU Classifier Performance

For long agent prompts (5K-20K characters, common in TerminalBench and SWE-bench), **GPU is strongly recommended** to avoid classification timeouts. If running on CPU, set `--max-classification-chars 1500` to truncate prompts before classification.

## Troubleshooting

### Classification timeouts on CPU

Long agent prompts (>5K chars) take 15-25s on CPU. Fix: use `--max-classification-chars 1500` to send only the tail of each prompt (where the actual task lives).

### BadRequestError on Nemotron

Nemotron Super has a 131K context window. If input tokens + `max_output_tokens` exceeds this, you get a 400 error. Fix: lower `--max-output-tokens` (32K is a safe default).

### Classification endpoint not responding

Check the vLLM-SR container logs:

```bash
docker logs vllm-sr-cuda --tail 50
```

The classifier takes 1-2 minutes to load models on first start.

### Routing split is wrong

Check confidence distribution by watching the switchyard server logs — each classification logs the confidence score. Adjust `--confidence-threshold` to shift the split.

## See Also

- [plugins/README.md](../nemo_switchyard/plugins/README.md) — plugin architecture and vLLM-SR setup
- [terminal_bench_testing.md](terminal_bench_testing.md) — TerminalBench with RouteLLM (alternative router)
- [configs/vllm-sr/](../configs/vllm-sr/) — Dockerfile.cuda and experiment config
