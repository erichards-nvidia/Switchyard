# vLLM Semantic Router Configs

Configuration files for running the vLLM Semantic Router (vLLM-SR) with nemo-switchyard.

## Files

| File | Description |
|------|-------------|
| `config-tb-experiment.yaml` | vLLM-SR config for TerminalBench 2.0 experiments. Routes between GPT-5.2 (strong) and Nemotron Super (weak) using complexity signals and domain classification. |
| `Dockerfile.cuda` | Multi-stage Docker build for GPU-accelerated vLLM-SR. Compiles Rust candle-binding with CUDA + Flash Attention, targets H100 (compute capability 9.0). |

## Usage

Build the CUDA image (run from the semantic-router repo root):

```bash
docker build -f Dockerfile.cuda -t vllm-sr:cuda .
```

Start the container:

```bash
docker run -d --name vllm-sr-cuda \
    --gpus "device=1" \
    -p 8080:8080 -p 8081:8081 \
    -v $(pwd)/config-tb-experiment.yaml:/app/config.yaml \
    -v /path/to/semantic-router/models:/app/models \
    vllm-sr:cuda
```

See [docs/vllm_semantic_router_benchmark.md](../../docs/vllm_semantic_router_benchmark.md) for the full experiment guide.
