#!/usr/bin/env python3
"""Unified CLI entry point for the V2 (``SwitchyardV2``) server.

Subcommands:
    passthrough    Direct proxy to a single OpenAI-compatible backend.
    launch claude  One-command UX — start a passthrough proxy and spawn
                   Claude Code against it in the same terminal.

Examples::

    nemo-switchyard-v2 passthrough --port 4000 --api-key sk-...
    nemo-switchyard-v2 passthrough --inbound anthropic --base-url https://...
    nemo-switchyard-v2 launch claude --model nvidia/moonshotai/kimi-k2.5

V2 is intentionally lean — each subcommand delegates to
:class:`SwitchyardV2Recipes`, which owns chain assembly.  Shared CLI
plumbing (arg parsing, secrets loading, credential resolution, final
server wire-up) lives in :mod:`.server_util` (same package) and is
reused unchanged from the V1 entry point.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping

from nemo_switchyard.foundation.infra.recipes import SwitchyardV2Recipes
from nemo_switchyard.foundation.server.server_util import (
    add_common_args,
    build_and_serve,
    load_secrets,
    resolve_config_with_secrets,
    resolve_credentials_from_env,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Subcommand: passthrough
# ---------------------------------------------------------------------------


def _cmd_passthrough(args: argparse.Namespace) -> None:
    """Direct proxy to a single OpenAI-compatible backend via ``SwitchyardV2``."""
    inbound = args.inbound or "openai"
    check_anthropic = inbound in ("anthropic", "both")
    api_key, base_url = resolve_credentials_from_env(
        args, check_anthropic=check_anthropic,
    )

    # Fall back to secrets.json for port + credentials (mirrors V1 behavior).
    secrets = load_secrets()
    if secrets:
        first_provider: Mapping[str, object] = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            api_key_value = first_provider.get("api_key")
            if api_key is None and isinstance(api_key_value, str):
                api_key = api_key_value
            base_url_value = first_provider.get("base_url")
            if base_url is None and isinstance(base_url_value, str):
                base_url = base_url_value
        server_section = secrets.get("server", {})
        if args.port is None and isinstance(server_section, dict):
            port_value = server_section.get("port")
            if isinstance(port_value, (int, str)):
                args.port = int(port_value)

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key, an appropriate env var, "
            "or add secrets/secrets.json."
        )

    switchyard = SwitchyardV2Recipes.passthrough_recipe(
        api_key=api_key,
        base_url=base_url,
        timeout=args.timeout,
    )

    logger.info(
        "SwitchyardV2 passthrough: inbound=%s, base_url=%s",
        inbound, base_url or "<default>",
    )

    build_and_serve(args, switchyard, inbound_default="openai")


# ---------------------------------------------------------------------------
# Subcommand: launch claude
# ---------------------------------------------------------------------------


_DEFAULT_INFERENCE_HUB_BASE_URL = "https://inference-api.nvidia.com/v1"


def _cmd_launch_claude(args: argparse.Namespace) -> None:
    """One-command UX: start a V2 passthrough proxy and spawn ``claude`` against it."""
    from nemo_switchyard.foundation.server.launch_claude import launch_claude

    # Inference Hub API keys live under NVIDIA_API_KEY in practice; fall
    # back to OPENAI_API_KEY (and ANTHROPIC_API_KEY for completeness).
    # ``api_base`` is the legacy arg name ``resolve_config_with_secrets``
    # expects; map it from ``--base-url``.
    args.api_base = args.base_url
    api_key, base_url = resolve_config_with_secrets(
        args,
        api_key_env_vars=("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"),
        base_url_env_vars=("NVIDIA_BASE_URL", "OPENAI_BASE_URL"),
        secrets_section_priority=("nvidia",),
    )

    resolved_base_url = base_url or _DEFAULT_INFERENCE_HUB_BASE_URL
    if not api_key:
        logger.warning(
            "No API key resolved. Set --api-key, NVIDIA_API_KEY, OPENAI_API_KEY, "
            "or add secrets/secrets.json. Using 'dummy' as placeholder.",
        )
        api_key = "dummy"

    # ``argparse.REMAINDER`` keeps the ``--`` sentinel itself in the list, so
    # ``nemo-switchyard-v2 launch claude ... -- --version`` yields
    # ``['--', '--version']``. Strip the leading ``--`` before forwarding —
    # some CLI tools treat a bare ``--`` as a meaningful argument.
    claude_args = args.claude_args or []
    if claude_args and claude_args[0] == "--":
        claude_args = claude_args[1:]

    raise SystemExit(launch_claude(
        model=args.model,
        base_url=resolved_base_url,
        api_key=api_key,
        port=args.port,
        timeout=args.timeout,
        claude_args=claude_args,
    ))


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nemo-switchyard-v2",
        description="NemoSwitchyard V2 — chain-based LLM proxy server CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Server mode")

    # -- passthrough --
    pt = subparsers.add_parser(
        "passthrough",
        help="Direct proxy to a single OpenAI-compatible backend",
        description=(
            "Proxy requests to an OpenAI-compatible backend via the V2 "
            "chain. Serves OpenAI Chat Completions, OpenAI Responses, "
            "and Anthropic Messages inbound formats simultaneously — "
            "format translation happens inside the chain."
        ),
    )
    # V2's passthrough_recipe has no model override, so omit --model.
    add_common_args(pt, include_model=False)
    pt.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    pt.set_defaults(func=_cmd_passthrough)

    # -- launch --
    launch = subparsers.add_parser(
        "launch",
        help="Start proxy + spawn a CLI tool in one command (ollama-style UX)",
        description=(
            "Start a proxy and spawn a CLI tool pointed at it in the same "
            "terminal, tear it down when the tool exits."
        ),
    )
    launch_sub = launch.add_subparsers(dest="launch_target", help="Tool to launch")

    # -- launch claude --
    lc = launch_sub.add_parser(
        "claude",
        help="Launch Claude Code with a V2 passthrough proxy (one terminal, one command)",
        description=(
            "Starts a V2 passthrough proxy on an auto-picked free local "
            "port, then spawns `claude` with ANTHROPIC_BASE_URL, "
            "ANTHROPIC_AUTH_TOKEN, and ANTHROPIC_MODEL preset (ollama-style). "
            "Every request's model field is rewritten to --model and "
            "forwarded to --base-url (default: NVIDIA Inference Hub). "
            "Proxy shuts down when claude exits."
        ),
    )
    lc.add_argument(
        "--model", required=True,
        help="Model name on the backend (e.g. nvidia/moonshotai/kimi-k2.5)",
    )
    lc.add_argument(
        "--base-url", type=str, default=None,
        help=(
            "Backend base URL (default: "
            f"{_DEFAULT_INFERENCE_HUB_BASE_URL}, or NVIDIA_BASE_URL / "
            "OPENAI_BASE_URL env var)"
        ),
    )
    lc.add_argument(
        "--api-key", type=str, default=None,
        help="API key (falls back to NVIDIA_API_KEY, OPENAI_API_KEY, secrets.json)",
    )
    lc.add_argument(
        "--port", type=int, default=None,
        help="Proxy port (default: auto-pick free port)",
    )
    lc.add_argument(
        "--timeout", type=float, default=None,
        help="Request timeout in seconds for the backend LLM client",
    )
    lc.add_argument(
        "claude_args", nargs=argparse.REMAINDER,
        help="Args forwarded to claude (prefix with `--`, e.g. `-- --version`)",
    )
    lc.set_defaults(func=_cmd_launch_claude)

    def _launch_help(args: argparse.Namespace) -> None:  # noqa: ARG001
        launch.print_help()
        raise SystemExit(1)
    launch.set_defaults(func=_launch_help)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """V2 NemoSwitchyard server CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = _build_parser()
    args = parser.parse_args()

    if not hasattr(args, "func"):
        parser.print_help()
        raise SystemExit(1)

    args.func(args)


if __name__ == "__main__":
    main()
