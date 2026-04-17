#!/usr/bin/env python3
"""Unified CLI entry point for the V2 (``SwitchyardV2``) server.

Subcommands:
    passthrough   Direct proxy to a single OpenAI-compatible backend.

Examples::

    nemo-switchyard-v2 passthrough --port 4000 --api-key sk-...
    nemo-switchyard-v2 passthrough --inbound anthropic --base-url https://...

V2 is intentionally lean — each subcommand delegates to
:class:`SwitchyardV2Recipes`, which owns chain assembly.  Shared CLI
plumbing (arg parsing, secrets loading, credential resolution, final
server wire-up) lives in
:mod:`nemo_switchyard.foundation.server.server_util` and is reused
unchanged from the V1 entry point.
"""

from __future__ import annotations

import argparse
import logging

from nemo_switchyard.foundation.infra.recipes import SwitchyardV2Recipes
from nemo_switchyard.foundation.server.server_util import (
    add_common_args,
    build_and_serve,
    load_secrets,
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
        first_provider = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            api_key = api_key or first_provider.get("api_key")
            base_url = base_url or first_provider.get("base_url")
        server_section = secrets.get("server", {})
        if (
            args.port is None
            and isinstance(server_section, dict)
            and "port" in server_section
        ):
            args.port = int(server_section["port"])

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
