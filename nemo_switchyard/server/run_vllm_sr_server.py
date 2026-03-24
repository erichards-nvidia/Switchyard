#!/usr/bin/env python3
"""CLI entry point for running NemoSwitchyard with the vLLM Semantic Router plugin.

Routes requests through a running vLLM-SR instance for signal-based
classification, then calls the selected model via LiteLLM.
Serves an OpenAI-compatible API.

Start the server:
    # Minimal (vLLM-SR on localhost:8081, NVIDIA backend):
    python -m nemo_switchyard.server.run_vllm_sr_server \\
        --api-key $OPENAI_API_KEY

    # Full configuration:
    python -m nemo_switchyard.server.run_vllm_sr_server \\
        --classification-url http://localhost:8080/api/v1/classify/intent \\
        --default-model openai/nvidia/openai/gpt-oss-120b \\
        --api-base https://inference-api.nvidia.com/v1 \\
        --api-key $OPENAI_API_KEY \\
        --model-mapping '{"nvidia/openai/gpt-oss-120b":"openai/nvidia/openai/gpt-oss-120b","nvidia/openai/gpt-oss-20b":"openai/nvidia/openai/gpt-oss-20b"}' \\
        --port 4000

Test with curl:
    # Simple chat completion
    curl http://localhost:4000/v1/chat/completions \\
        -H "Content-Type: application/json" \\
        -d '{
          "model": "auto",
          "messages": [{"role": "user", "content": "Hello, how are you?"}],
          "max_tokens": 128
        }'

    # Complex query (should route to strong model)
    curl http://localhost:4000/v1/chat/completions \\
        -H "Content-Type: application/json" \\
        -d '{
          "model": "auto",
          "messages": [{"role": "user", "content": "Prove that the integral of e^(-x^2) from -inf to inf equals sqrt(pi)."}],
          "max_tokens": 512
        }'

    # Streaming
    curl http://localhost:4000/v1/chat/completions \\
        -H "Content-Type: application/json" \\
        -d '{
          "model": "auto",
          "messages": [{"role": "user", "content": "Write a haiku about routing."}],
          "stream": true
        }'

Run benchmarks (server must be running):
    # TerminalBench against the vLLM-SR proxy
    uv run python -m benchmark.run_benchmarks -b terminalbench2 \\
        -u http://localhost:4000/v1 -m auto --n-concurrent 5

    # BFCL benchmark
    uv run python -m benchmark.run_benchmarks -b bfcl \\
        -u http://localhost:4000/v1 -m auto --n-concurrent 10

    # Quick smoke test
    uv run python -m benchmark.run_benchmarks -b terminalbench2 \\
        -u http://localhost:4000/v1 -m auto --smoke-test
"""

import argparse
import json
import logging
import os
from pathlib import Path

DEFAULT_DATASET = "terminal-bench-core==0.1.1"


class Colors:
    RED = "\033[0;31m"
    GREEN = "\033[0;32m"
    YELLOW = "\033[1;33m"
    BLUE = "\033[0;34m"
    CYAN = "\033[0;36m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    NC = "\033[0m"


def colored(text: str, color: str) -> str:
    return f"{color}{text}{Colors.NC}"

from nemo_switchyard.nemo_switchyard_recipes import NemoSwitchyardRecipes
from nemo_switchyard.server.nemo_switchyard_server import NemoSwitchyardServer
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig
from nemo_switchyard.server.endpoints import HealthEndpoint, OpenAIChatEndpoint, OpenAIResponsesEndpoint, RoutingStatsEndpoint

_REPO_ROOT = Path(__file__).parent.parent.parent
_DEFAULT_SECRETS_FILE = _REPO_ROOT / "secrets" / "secrets.json"


def _load_secrets(secrets_file: Path | None = None) -> dict:
    """Load secrets from secrets.json, returning an empty dict if not found."""
    path = secrets_file or _DEFAULT_SECRETS_FILE
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "NemoSwitchyard vLLM-SR Server - routes requests via a running "
            "vLLM Semantic Router instance. Serves /v1/chat/completions and /v1/responses."
        ),
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    parser.add_argument(
        "--classification-url",
        type=str,
        default="http://localhost:8080/api/v1/classify/intent",
        help="vLLM-SR classification endpoint URL (default: http://localhost:8080/api/v1/classify/intent)",
    )
    parser.add_argument(
        "--default-model",
        type=str,
        default="openai/openai/openai/gpt-5.2",
        help="Fallback model when classification fails (default: openai/openai/openai/gpt-5.2)",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default="https://inference-api.nvidia.com/v1",
        help="API base URL for the LLM backend (default: https://inference-api.nvidia.com/v1, falls back to secrets.json)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the LLM backend (falls back to secrets.json, then OPENAI_API_KEY env var)",
    )
    _default_model_mapping = json.dumps({
        "openai/gpt-5.2": "openai/openai/openai/gpt-5.2",
        "nvidia/nvidia/nemotron-3-super-v3": "openai/nvidia/nvidia/nemotron-3-super-v3",
        "nvidia/llama-3.3-nemotron-super-49b-v1.5": "openai/nvidia/nvidia/llama-3.3-nemotron-super-49b-v1.5",
    })
    parser.add_argument(
        "--model-mapping",
        type=str,
        default=_default_model_mapping,
        help='JSON mapping of vLLM-SR model names to LiteLLM names. '
             f'Default: {_default_model_mapping}',
    )
    parser.add_argument(
        "--classification-timeout",
        type=float,
        default=10.0,
        help="HTTP timeout in seconds for vLLM-SR classification requests (default: 10.0)",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=0,
        help="Maximum input token budget for context-window trimming. 0 = disabled (default).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=32000,
        help="Default max_tokens when the client omits it (default: 32000).",
    )
    parser.add_argument(
        "--max-classification-chars",
        type=int,
        default=0,
        help="Max chars sent to classifier. 0 = no truncation (default). "
             "The complexity classifier uses embedding similarity which handles long inputs natively.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help="Min classifier confidence to trust the routing decision. "
             "Below this, escalate to --strong-model. 0 = disabled (default: 0.0).",
    )
    parser.add_argument(
        "--strong-model",
        type=str,
        default="",
        help="Model to escalate to when confidence is below threshold. "
             "Uses the mapped model name. Defaults to --default-model if empty.",
    )
    parser.add_argument(
        "--agent", type=str, default="terminus-2",
        choices=["terminus", "terminus-2"],
        help="Agent name for the tb run command (default: terminus-2)",
    )
    parser.add_argument(
        "--dataset", type=str, default=DEFAULT_DATASET,
        help=f"Dataset for the tb run command (default: {DEFAULT_DATASET})",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Suppress noisy LiteLLM INFO logs during benchmarks
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)

    secrets_api_key = None
    secrets_base_url = None
    secrets_port = None
    secrets = _load_secrets()
    if secrets:
        first_provider = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            secrets_api_key = first_provider.get("api_key")
            secrets_base_url = first_provider.get("base_url")
            logger.info("Loaded secrets from %s", _DEFAULT_SECRETS_FILE)
        server_section = secrets.get("server", {})
        if isinstance(server_section, dict) and "port" in server_section:
            secrets_port = int(server_section["port"])

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or secrets_api_key
    api_base = args.api_base or secrets_base_url
    port = args.port or secrets_port or 4000

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key, add secrets/secrets.json, "
            "or set OPENAI_API_KEY environment variable."
        )

    model_mapping: dict[str, str] = {}
    if args.model_mapping:
        model_mapping = json.loads(args.model_mapping)

    max_context_tokens = args.max_context_tokens or int(
        os.environ.get("MAX_CONTEXT_TOKENS", "0")
    )

    switchyard = NemoSwitchyardRecipes.vllm_semantic_router_recipe(
        classification_url=args.classification_url,
        default_model=args.default_model,
        api_base=api_base,
        api_key=api_key,
        model_mapping=model_mapping,
        timeout=args.classification_timeout,
        max_context_tokens=max_context_tokens,
        default_max_tokens=args.max_output_tokens,
        max_classification_chars=args.max_classification_chars,
        confidence_threshold=args.confidence_threshold,
        strong_model=args.strong_model,
    )

    strategy = switchyard.strategies[0]
    endpoints = [HealthEndpoint(), OpenAIChatEndpoint(), OpenAIResponsesEndpoint()]
    if hasattr(strategy, "get_routing_stats") and hasattr(strategy, "reset_routing_stats"):
        endpoints.append(RoutingStatsEndpoint(strategy))

    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=endpoints,
        config=NemoSwitchyardServerConfig(host=args.host, port=port),
    )

    logger.info("Starting vLLM-SR server on %s:%d", args.host, port)
    logger.info(
        "Classification URL: %s | Default model: %s",
        args.classification_url, args.default_model,
    )
    if api_base:
        logger.info("LLM API base: %s", api_base)

    base = f"http://localhost:{port}"
    model_name = f"openai/{args.default_model.removeprefix('openai/')}"

    tb_cmd = (
        f"OPENAI_BASE_URL={base}/v1 "
        f"OPENAI_API_KEY=dummy "
        f"tb run "
        f"--dataset {args.dataset} "
        f"--agent {args.agent} "
        f"--model {model_name}"
    )
    tb_smoke_cmd = f"{tb_cmd} --task-id hello-world"

    curl_simple = (
        f"curl {base}/v1/chat/completions \\\n"
        f"      -H \"Content-Type: application/json\" \\\n"
        f"      -d '{{\"model\": \"auto\", \"messages\": "
        f"[{{\"role\": \"user\", \"content\": \"Hello!\"}}], \"max_tokens\": 128}}'"
    )
    curl_complex = (
        f"curl {base}/v1/chat/completions \\\n"
        f"      -H \"Content-Type: application/json\" \\\n"
        f"      -d '{{\"model\": \"auto\", \"messages\": "
        f"[{{\"role\": \"user\", \"content\": \"Prove the Riemann hypothesis.\"}}], \"max_tokens\": 512}}'"
    )

    print(flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(colored("  Server is ready!", Colors.GREEN), flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(flush=True)
    print("  Open another terminal and run one of:", flush=True)
    print(flush=True)
    print(colored("  Smoke test (single task, ~2 min):", Colors.BOLD), flush=True)
    print(f"    {tb_smoke_cmd}", flush=True)
    print(flush=True)
    print(colored("  Full TerminalBench run (~2-6 hours):", Colors.BOLD), flush=True)
    print(f"    {tb_cmd}", flush=True)
    print(flush=True)
    print(colored("  Curl test (simple):", Colors.BOLD), flush=True)
    print(f"    {curl_simple}", flush=True)
    print(flush=True)
    print(colored("  Curl test (complex, should route to strong model):", Colors.BOLD), flush=True)
    print(f"    {curl_complex}", flush=True)
    print(flush=True)
    print(colored("  Health check:", Colors.BOLD), flush=True)
    print(f"    curl {base}/health", flush=True)
    print(flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(colored("  Press Ctrl+C to stop the server.", Colors.DIM), flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(flush=True)

    server.serve(reload=args.reload)


if __name__ == "__main__":
    main()
