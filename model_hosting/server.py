"""Launch a vLLM OpenAI-compatible server for a HuggingFace model."""

import argparse
import os
import subprocess
import sys

from gpu import detect_gpus, get_cuda_visible_devices, get_usable_gpus, print_gpu_info

DEFAULT_PORT = 8000
DEFAULT_HOST = "0.0.0.0"


# Map model name patterns to vLLM reasoning parser names.
# Order matters — first match wins.
_REASONING_PARSER_AUTO: list[tuple[str, str]] = [
    ("deepseek-r1", "deepseek_r1"),
    ("deepseek-v3", "deepseek_v3"),
    # Qwen3 base/instruct models think, but Coder variants do not.
    ("qwen3", "qwen3"),
]

# Models that match a parser pattern above but should NOT use a
# reasoning parser (they don't emit <think> tags).
_REASONING_PARSER_EXCLUDE: list[str] = [
    "coder",
]


def _auto_detect_reasoning_parser(model: str) -> str | None:
    """Return a reasoning parser name if the model is a known thinking model."""
    model_lower = model.lower()
    for exclude in _REASONING_PARSER_EXCLUDE:
        if exclude in model_lower:
            return None
    for pattern, parser in _REASONING_PARSER_AUTO:
        if pattern in model_lower:
            return parser
    return None


def build_vllm_cmd(args: argparse.Namespace, tensor_parallel: int) -> list[str]:
    """Build the vllm serve command."""
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--host", args.host,
        "--port", str(args.port),
        "--tensor-parallel-size", str(tensor_parallel),
    ]

    if args.max_model_len:
        cmd.extend(["--max-model-len", str(args.max_model_len)])
    if args.quantization:
        cmd.extend(["--quantization", args.quantization])
    if args.dtype:
        cmd.extend(["--dtype", args.dtype])
    if args.gpu_memory_utilization:
        cmd.extend(["--gpu-memory-utilization", str(args.gpu_memory_utilization)])
    if args.served_model_name:
        cmd.extend(["--served-model-name", args.served_model_name])
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")

    # Reasoning parser: explicit flag > auto-detect from model name
    reasoning_parser = args.reasoning_parser
    if reasoning_parser == "auto":
        reasoning_parser = _auto_detect_reasoning_parser(args.model)
    elif reasoning_parser == "none":
        reasoning_parser = None
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", reasoning_parser])

    # Tool calling support
    if args.enable_auto_tool_choice:
        cmd.append("--enable-auto-tool-choice")
    if args.tool_call_parser:
        cmd.extend(["--tool-call-parser", args.tool_call_parser])

    if args.extra:
        cmd.extend(args.extra)

    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Host a HuggingFace model with vLLM (OpenAI-compatible API)",
    )
    parser.add_argument("model", help="HuggingFace model ID (e.g. meta-llama/Llama-3.1-70B-Instruct)")
    parser.add_argument("--port", "-p", type=int, default=DEFAULT_PORT, help=f"Server port (default: {DEFAULT_PORT})")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Server host (default: {DEFAULT_HOST})")
    parser.add_argument("--max-model-len", type=int, default=None, help="Max sequence length (reduces VRAM usage)")
    parser.add_argument("--quantization", "-q", choices=["awq", "gptq", "fp8", "bitsandbytes"], default=None, help="Quantization method")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16"], default=None, help="Model dtype")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None, help="Fraction of GPU memory to use (default: 0.9)")
    parser.add_argument("--served-model-name", default=None, help="Override model name in API responses")
    parser.add_argument("--trust-remote-code", action="store_true", help="Trust remote code from HuggingFace")
    parser.add_argument("--reasoning-parser", default="auto",
                        help="vLLM reasoning parser for thinking models (default: auto-detect from model name, "
                             "'none' to disable, or explicit name like 'qwen3', 'deepseek_r1')")
    parser.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU indices (default: auto-detect, excludes GPUs with <16 GiB VRAM)")
    parser.add_argument("--enable-auto-tool-choice", action="store_true", help="Enable vLLM auto tool choice for function calling")
    parser.add_argument("--tool-call-parser", default=None, help="vLLM tool call parser (e.g. 'hermes', 'mistral', 'llama3_json')")
    parser.add_argument("extra", nargs="*", help="Extra arguments passed directly to vLLM")
    args = parser.parse_args()

    # GPU setup
    if args.gpus:
        requested = {int(i) for i in args.gpus.split(",")}
        all_gpus = detect_gpus()
        gpus = [g for g in all_gpus if g["index"] in requested]
    else:
        gpus = get_usable_gpus()

    if not gpus:
        print("Error: No usable GPUs found.", file=sys.stderr)
        return 1

    tensor_parallel = len(gpus)
    cuda_devices = get_cuda_visible_devices(gpus)

    # Print config
    print("=" * 60)
    print("  vLLM Model Server")
    print("=" * 60)
    print(f"  Model:          {args.model}")
    print(f"  Endpoint:       http://{args.host}:{args.port}/v1")
    print_gpu_info(gpus)
    if args.quantization:
        print(f"  Quantization:   {args.quantization}")
    if args.max_model_len:
        print(f"  Max model len:  {args.max_model_len}")
    # Resolve reasoning parser for banner
    rp = args.reasoning_parser
    if rp == "auto":
        rp = _auto_detect_reasoning_parser(args.model) or "(none — no match)"
    elif rp == "none":
        rp = "(disabled)"
    print(f"  Reasoning:      {rp}")
    if args.enable_auto_tool_choice:
        print(f"  Tool calling:   {args.tool_call_parser or 'auto'}")
    print("=" * 60)
    print()

    # Set GPU visibility — PCI_BUS_ID ensures consistent ordering across mixed GPU systems
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices

    # Launch vLLM
    cmd = build_vllm_cmd(args, tensor_parallel)
    print(f"  Running: {' '.join(cmd)}")
    print()

    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        print("\nServer stopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
