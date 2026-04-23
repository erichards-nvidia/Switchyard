---
name: host-model
description: Host a HuggingFace model locally with vLLM on GPU. Use this skill when asked to host, serve, deploy, or run a model locally with vLLM.
---

# Host Model Locally with vLLM

Launch a HuggingFace model as an OpenAI-compatible API server using vLLM and the `model_hosting/` scripts.

## Parameters

Extract these from the user's request. Use defaults if not specified:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model` | _(required)_ | HuggingFace model ID (e.g. `Qwen/Qwen3.5-122B-A10B-FP8`) |
| `gpus` | `auto` | Comma-separated GPU indices, or `auto` to auto-detect (excludes GPUs with <16 GiB VRAM) |
| `port` | `8000` | Server port |
| `quantization` | _(none)_ | Quantization method: `fp8`, `awq`, `gptq`, `bitsandbytes` |
| `max_model_len` | _(none)_ | Max sequence length (reduces VRAM usage) |
| `dtype` | _(none)_ | Model dtype: `auto`, `float16`, `bfloat16` |
| `gpu_memory_utilization` | _(none)_ | Fraction of GPU memory to use (0.0-1.0) |
| `served_model_name` | _(none)_ | Override model name in API responses |
| `trust_remote_code` | `true` | Trust remote code from HuggingFace |

## Hardware Context

This workstation has:
- **GPU 0**: NVIDIA RTX A400 (4 GiB) — too small for hosting, excluded by auto-detect
- **GPU 1**: NVIDIA RTX PRO 6000 Blackwell (96 GiB)
- **GPU 2**: NVIDIA RTX PRO 6000 Blackwell (96 GiB)
- **Total usable VRAM**: 192 GiB across GPUs 1 & 2
- **IOMMU**: Disabled via kernel param (`amd_iommu=off`) — required for TP=2 to work

## Workflow

### Step 1: Check GPU availability

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits
```

Verify the requested GPUs are available and not already occupied by another model. If GPUs are heavily in use, warn the user.

### Step 2: Check for port conflicts

```bash
lsof -ti:${port} 2>/dev/null
```

If something is already running on the port, tell the user and ask whether to kill it.

### Step 3: Estimate VRAM requirements

Before launching, estimate whether the model will fit:

| Precision | VRAM per billion params |
|-----------|------------------------|
| bf16/fp16 | ~2 GB per 1B params |
| fp8 | ~1 GB per 1B params |
| awq/gptq (4-bit) | ~0.5 GB per 1B params |

For MoE models, use total parameter count (not active params) since all experts must be loaded.

Compare against available VRAM. If it won't fit:
- Suggest an FP8 variant if the user requested a bf16 model
- Suggest `--quantization fp8` if no pre-quantized variant exists
- Suggest reducing `--max-model-len` if the model barely fits (helps with KV cache, not weights)

### Step 4: Launch the server

```bash
./model_hosting/host_model.sh ${model} \
    --gpus ${gpus} \
    --port ${port} \
    --trust-remote-code
```

Add optional flags only if specified:
- `--quantization ${quantization}` if set
- `--max-model-len ${max_model_len}` if set
- `--dtype ${dtype}` if set
- `--gpu-memory-utilization ${gpu_memory_utilization}` if set
- `--served-model-name ${served_model_name}` if set

Use `run_in_background: true` for this command. Set `timeout: 600000` (10 min).

### Step 5: Monitor startup

Poll the server output until either:
- The server logs `Application startup complete.` — success
- An error appears (OOM, missing model, etc.) — report to user

Check progress every 15-30 seconds by tailing the background task output file. Key milestones to report:
1. NCCL initialization (for multi-GPU)
2. Weight loading progress (shard count)
3. CUDA graph capture
4. Server ready

### Step 6: Verify with test request

Once the server is up, run the test client:

```bash
.venv/bin/python model_hosting/client.py --port ${port}
```

This auto-detects the model name and sends a simple test prompt.

### Step 7: Report summary

Print a summary:

```
Model hosted successfully:
  Model:       Qwen/Qwen3.5-122B-A10B-FP8
  Endpoint:    http://localhost:${port}/v1
  GPUs:        2x NVIDIA RTX PRO 6000 Blackwell (TP=2)
  VRAM used:   58.23 GiB per GPU
  KV cache:    492,560 tokens
  Max context: 262,144 tokens
```

## Troubleshooting

### OOM during weight loading
The model is too large for available VRAM. Solutions:
- Use an FP8 variant (halves weight memory)
- Add `--quantization fp8` for on-the-fly quantization
- Reduce `--max-model-len` (only helps if OOM is during KV cache allocation, not weight loading)
- Increase tensor parallelism (use more GPUs)

### NCCL hang with TP=2
If multi-GPU hangs after NCCL init, check:
1. IOMMU must be disabled: `cat /proc/cmdline` should contain `amd_iommu=off`
2. If not, add it: `sudo sed -i 's/GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 amd_iommu=off"/' /etc/default/grub && sudo update-grub && sudo reboot`
3. Try `NCCL_P2P_DISABLE=1` as a partial workaround

### Missing MoE config warning
`Using default MoE config. Performance might be sub-optimal!` — this is normal for new GPU architectures. Performance is fine, just not auto-tuned.

## Important Notes

- Always use `--trust-remote-code` for Qwen models
- The server exposes OpenAI-compatible endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`
- For MoE models (like Qwen3.5-122B-A10B), the "122B" is total params — all must fit in VRAM even though only 10B are active per token
- FP8 variants (e.g. `Qwen/Qwen3.5-122B-A10B-FP8`) are preferred over runtime `--quantization fp8` as they have calibrated scales
- The server runs on `0.0.0.0` by default (accessible from network, not just localhost)
