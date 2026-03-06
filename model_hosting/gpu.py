"""GPU detection and configuration for model hosting."""

import subprocess
import sys


# Minimum VRAM in MiB to consider a GPU usable for model hosting.
MIN_VRAM_MIB: int = 16_000


def detect_gpus() -> list[dict]:
    """Detect available NVIDIA GPUs via nvidia-smi.

    Returns a list of dicts with keys: index, name, vram_mib.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"Error: nvidia-smi failed: {e}", file=sys.stderr)
        return []

    gpus = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "vram_mib": int(parts[2]),
            })
    return gpus


def get_usable_gpus(min_vram_mib: int = MIN_VRAM_MIB) -> list[dict]:
    """Return GPUs with enough VRAM for model hosting."""
    gpus = detect_gpus()
    return [g for g in gpus if g["vram_mib"] >= min_vram_mib]


def get_cuda_visible_devices(gpus: list[dict]) -> str:
    """Return comma-separated GPU indices for CUDA_VISIBLE_DEVICES."""
    return ",".join(str(g["index"]) for g in gpus)


def get_total_vram_gib(gpus: list[dict]) -> float:
    """Return total VRAM across GPUs in GiB."""
    return sum(g["vram_mib"] for g in gpus) / 1024


def print_gpu_info(gpus: list[dict]) -> None:
    """Print a summary of usable GPUs."""
    total = get_total_vram_gib(gpus)
    print(f"  Usable GPUs:    {len(gpus)}")
    for g in gpus:
        print(f"    GPU {g['index']}: {g['name']} ({g['vram_mib'] / 1024:.0f} GiB)")
    print(f"  Total VRAM:     {total:.0f} GiB")
    print(f"  Tensor parallel: {len(gpus)}")
