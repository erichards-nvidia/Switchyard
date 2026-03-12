#!/usr/bin/env bash
# Host a HuggingFace model locally using vLLM.
#
# Usage:
#   ./host_model.sh meta-llama/Llama-3.1-70B-Instruct
#   ./host_model.sh meta-llama/Llama-3.1-70B-Instruct --port 8001
#   ./host_model.sh meta-llama/Llama-3.1-70B-Instruct --gpus 1         # single GPU
#   ./host_model.sh meta-llama/Llama-3.1-70B-Instruct --gpus 0,1,2     # all GPUs
#   ./host_model.sh meta-llama/Llama-3.1-70B-Instruct -q awq --max-model-len 4096
#
# This script:
#   1. Installs vLLM if not already present
#   2. Delegates to server.py (auto-detects GPUs, excludes those with <16 GiB VRAM)
#   3. Launches an OpenAI-compatible API server

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VLLM_VENV="$REPO_ROOT/.venv-vllm"
VENV_PYTHON="$VLLM_VENV/bin/python"

# ── Ensure CUDA_HOME points to a recent toolkit ──────────────────
if [[ -z "${CUDA_HOME:-}" ]]; then
    for cuda_dir in /usr/local/cuda-12.9 /usr/local/cuda-12 /usr/local/cuda; do
        if [[ -x "$cuda_dir/bin/nvcc" ]]; then
            export CUDA_HOME="$cuda_dir"
            export PATH="$CUDA_HOME/bin:$PATH"
            break
        fi
    done
fi

# ── Create a Python 3.12 venv for vLLM if needed ─────────────────
# vLLM requires Python <=3.13; the project venv may use 3.14+.
if [[ ! -x "$VENV_PYTHON" ]]; then
    PYTHON_BIN=""
    for candidate in python3.12 python3.13 python3.11; do
        if command -v "$candidate" &>/dev/null; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
    if [[ -z "$PYTHON_BIN" ]]; then
        echo "Error: vLLM requires Python 3.11-3.13 but none found on PATH."
        echo "Install Python 3.12 or 3.13 first."
        exit 1
    fi
    echo "Creating vLLM venv at $VLLM_VENV (using $PYTHON_BIN)..."
    "$PYTHON_BIN" -m venv "$VLLM_VENV"
    "$VENV_PYTHON" -m pip install --upgrade pip
    echo "vLLM venv created."
    echo
fi

# ── Install vLLM if missing ───────────────────────────────────────
if ! "$VENV_PYTHON" -c "import vllm" 2>/dev/null; then
    echo "vLLM not found. Installing (this may take a few minutes)..."
    "$VENV_PYTHON" -m pip install vllm
    echo "vLLM installed."
    echo
fi

# ── Check args ────────────────────────────────────────────────────
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <model_id> [options]"
    echo
    echo "Examples:"
    echo "  $0 meta-llama/Llama-3.1-70B-Instruct"
    echo "  $0 meta-llama/Llama-3.1-70B-Instruct --port 8001"
    echo "  $0 meta-llama/Llama-3.1-70B-Instruct --gpus 1         # single GPU"
    echo "  $0 meta-llama/Llama-3.1-70B-Instruct --gpus 0,1,2     # all GPUs"
    echo "  $0 meta-llama/Llama-3.1-70B-Instruct -q awq --max-model-len 4096"
    echo "  $0 Qwen/Qwen2.5-72B-Instruct --trust-remote-code"
    echo
    echo "Options are passed through to vLLM. Run '$0 --help' for all options."
    exit 1
fi

# ── Launch ────────────────────────────────────────────────────────
exec env PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$VENV_PYTHON" "$SCRIPT_DIR/server.py" "$@"
