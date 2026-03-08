# Model Hosting Investigation Report

**Date:** 2026-03-07
**Workstation:** AMD Ryzen Threadripper PRO 7965WX, 64 GB RAM, Ubuntu (kernel 6.17.0-14)

## Hardware

| GPU | Device | VRAM | PCIe | IOMMU Group |
|-----|--------|------|------|-------------|
| GPU 0 | NVIDIA RTX A400 | 4 GiB | — | 29 |
| GPU 1 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 96 GiB | NODE | 43 |
| GPU 2 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | 96 GiB | NODE | 9 |

- **PCIe topology:** GPUs 1 & 2 connected via `NODE` (through CPU PCIe bridges, no NVLink)
- **P2P support:** `nvidia-smi topo -p2p r` reports GPU 1↔2 as `OK`

## Test Results

### Single GPU (TP=1): Works

| Model | GPU | Status | Notes |
|-------|-----|--------|-------|
| Qwen3-8B (bf16) | GPU 1 | **Pass** | Loaded in ~2 min, inference works correctly |
| Qwen3-Coder-Next-FP8 (80 GB) | GPU 2 | Untested | Should fit with ~15 GB headroom |

### Dual GPU (TP=2): Fails — All vLLM Versions

| vLLM Version | Model | Status | Symptom |
|--------------|-------|--------|---------|
| 0.16.0 (stable) | Qwen3-Coder-Next-FP8 | **Hang** | Stuck after NCCL init, workers at 100% CPU, no weight loading |
| 0.17.0rc1.dev124 (nightly) | Qwen3.5-122B-A10B-FP8 | **Hang** | Same — stuck after NCCL init |
| 0.17.0rc1.dev139 (latest nightly) | Qwen3-Coder-Next-FP8 | **Hang** | Same |
| 0.16.0 + `--enforce-eager` | Qwen3-Coder-Next-FP8 | **Hang** | Same (rules out torch.compile) |
| 0.16.0 + `NCCL_P2P_DISABLE=1` | Qwen3-Coder-Next-FP8 | **Partial** | Weights loaded (62%), CUDA graph capture completed, then hung on shm_broadcast |
| 0.16.0 + `NCCL_P2P_DISABLE=1` + `--enforce-eager` | Not tested | — | — |

### NCCL Environment Variables Tested

| Variable | Value | Effect |
|----------|-------|--------|
| `NCCL_P2P_DISABLE` | `1` | Partial fix — weights load, but hangs later |
| `NCCL_CUMEM_ENABLE` | `0` | No effect |
| `NCCL_NVLS_ENABLE` | `0` | No effect |
| `VLLM_WORKER_MULTIPROC_METHOD` | `fork` | Overridden back to `spawn` by vLLM (CUDA already initialized) |

## Root Cause: IOMMU Corrupts GPU P2P Transfers

### Evidence

A PyTorch P2P transfer test revealed **silent data corruption**:

```python
a = torch.randn(1024, 1024, device='cuda:0')  # GPU 1 (physical)
b = a.to('cuda:1')                              # GPU 2 (physical)
torch.allclose(a.cpu(), b.cpu())                 # False — DATA CORRUPTED
```

The transfer completes without errors, but the data is wrong. This causes NCCL allreduce
operations to produce inconsistent results across workers, leading to deadlocks.

### System State

- **IOMMU:** Active (`DMA-FQ` mode, 4 `ivhd` instances via AMD-Vi)
- **Kernel cmdline:** No `iommu=off` — IOMMU enabled by default
- **IOMMU groups:** 53 groups total; GPUs in separate groups (43, 9)
- **ACS (Access Control Services):** Not explicitly enabled on PCIe bridges

### Matching Known Issue

This is the exact same issue as [vllm-project/vllm#33041](https://github.com/vllm-project/vllm/issues/33041):
- Same CPU family: AMD Threadripper (PRO 7965WX vs 9960X)
- Same GPUs: 2x RTX PRO 6000 Blackwell Workstation Edition
- Same symptoms: TP=2 hang after NCCL init, TP=1 works
- Same fix: Disable IOMMU/ACS in BIOS

Also related: [vllm-project/vllm#34133](https://github.com/vllm-project/vllm/issues/34133) (8x B300 hang),
[NVIDIA/nccl#1999](https://github.com/NVIDIA/nccl/issues/1999) (NCCL-level report).

## Fix

### Option 1: Kernel Boot Parameter (recommended)

```bash
sudo sed -i 's/GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 amd_iommu=off"/' /etc/default/grub
sudo update-grub
sudo reboot
```

### Option 2: BIOS

Disable **IOMMU** and **ACS** in BIOS settings (under AMD CBS / NBIO or similar).

### Note

Disabling IOMMU means GPU passthrough to VMs (e.g., for KVM/QEMU) will not work. This is
acceptable for a dedicated model hosting workstation.

## Single-GPU Context Size Estimates (Qwen3-Coder-Next-FP8)

**Model:** Qwen3-Coder-Next-FP8 (512 experts, 10 active, 48 layers, FP8)
**KV cache per token:** 96 KB (48 layers × 4 KV heads × 128 head_dim × 2 bytes bf16 × 2 K+V)

| Configuration | GPU VRAM | Weights | Available for KV | Max Context |
|---------------|----------|---------|-----------------|-------------|
| Single GPU (90% util) | 96 GiB | 80 GB | ~9 GB | **~85K tokens** |
| Single GPU (95% util) | 96 GiB | 80 GB | ~14 GB | **~137K tokens** |
| Single GPU (100% util) | 96 GiB | 80 GB | ~19 GB | **~189K tokens** |
| TP=2 (90% util, IOMMU fixed) | 192 GiB | 80 GB | ~106 GB | **~1M tokens** |

### Practical Recommendation

For single-GPU hosting, use `--max-model-len 65536` (65K) to leave comfortable headroom for
concurrent requests and vLLM internal buffers. This is well within the model's native 262K
context window and sufficient for most coding tasks.

For TP=2 (after IOMMU fix), the full 262K context window can be used with room to spare.
