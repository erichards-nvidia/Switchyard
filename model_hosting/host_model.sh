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
VENV_PYTHON="$REPO_ROOT/.venv/bin/python"

# ── Check Python venv ─────────────────────────────────────────────
if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "Error: Python venv not found at $VENV_PYTHON"
    echo "Run ./setup.sh first."
    exit 1
fi

# ── Install vLLM if missing ───────────────────────────────────────
if ! "$VENV_PYTHON" -c "import vllm" 2>/dev/null; then
    echo "vLLM not found. Installing..."
    uv pip install vllm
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
exec "$VENV_PYTHON" "$SCRIPT_DIR/server.py" "$@"
